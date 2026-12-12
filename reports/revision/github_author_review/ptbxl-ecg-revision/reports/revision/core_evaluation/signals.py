"""Raw mV perturbations and attention presentation; no file/data access."""
import hashlib
import numpy as np
from integrity import require

def rng_for(ecg_id,condition):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'20241214:{ecg_id}:{condition}'.encode()).digest()[:8],'little'))

def transform(raw,condition,ecg_id):
    x=np.asarray(raw,dtype=np.float32);require(x.shape==(12,1000) and np.isfinite(x).all(),'raw shape/finite mV')
    out=x.copy();kind=condition['kind'];rng=rng_for(ecg_id,condition['id']);details=dict(domain='raw physical mV before filter/normalization',condition=condition['id'])
    if kind in ('raw_mask','raw_random_mask'):
        leads=condition.get('leads') if kind=='raw_mask' else rng.choice(12,condition['count'],replace=False).tolist()
        require(len(leads)==len(set(leads)) and all(0<=i<12 for i in leads),'lead mask');out[leads]=0;details['leads']=leads
    elif kind=='wander':
        phase=rng.uniform(0,2*np.pi);out+=condition['amplitude_mv']*np.sin(2*np.pi*condition['hz']*np.arange(1000)/100+phase)[None,:]
        details['phase']=float(phase)
    elif kind=='noise':
        # Demeaned RMS and exact per-lead finite-sample noise scaling.
        signal=x-x.mean(1,keepdims=True);rms=np.sqrt((signal**2).mean(1));noise=rng.normal(size=x.shape);noise-=noise.mean(1,keepdims=True)
        noise_rms=np.sqrt((noise**2).mean(1));scale=rms/(10**(condition['snr_db']/20));noise*=scale[:,None]/noise_rms[:,None]
        out+=noise.astype(np.float32)
        details['zero_rms_leads']=np.flatnonzero(rms==0).tolist()
        details['achieved_snr_db']=[float(20*np.log10(rms[i]/np.sqrt((noise[i]**2).mean()))) if rms[i]>0 else None for i in range(12)]
    else:raise ValueError('unregistered perturbation')
    return out,details

def preprocess(raw,preprocessor):
    return preprocessor(np.asarray(raw).T,normalization='per_record_zscore')

def post_mask(normalized,leads):
    """Separate sensitivity analysis domain; never labelled acquisition loss."""
    out=np.array(normalized,copy=True);require(out.shape==(12,1000),'normalized shape');out[leads]=0
    return out,dict(domain='post-preprocessing zero mask',leads=list(leads))

def attention_summary(weights):
    w=np.asarray(weights,float);require(w.ndim==2 and w.shape[1]==125 and np.isfinite(w).all() and (w>=0).all() and np.allclose(w.sum(1),1,atol=1e-5),'125 normalized attention positions')
    entropy=-(np.where(w>0,w*np.log(np.maximum(w,1e-300)),0)).sum(1)
    # Source architecture: Conv7 pad3 + four two-Conv7 residual blocks,
    # strides 1/2/2/2. Centers 0,8,..992 samples, receptive field145 samples.
    return dict(entropy=entropy,normalized_entropy=entropy/np.log(125),effective_support=np.exp(entropy),centers_seconds=np.arange(125)*.08,receptive_field_samples=145,clinical_interpretation='descriptive; overlapping receptive fields; clinician review required')

def representatives(ids,y,patients,per_class=2):
    used=set();out=[]
    for c in range(5):
        candidates=sorted(np.flatnonzero(y[:,c]==1),key=lambda i:hashlib.sha256(f'20241214:{ids[i]}'.encode()).hexdigest())
        available=[i for i in candidates if patients[i] not in used]
        for i in available[:per_class]:used.add(patients[i]);out.append(dict(class_index=c,ecg_id=int(ids[i]),patient_id=str(patients[i])))
    return out

def overlay(raw,normalized,w,path):
    summary=attention_summary(np.asarray(w)[None,:])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(12,2,figsize=(16,16),sharex=True);time=np.arange(1000)/100
    a=np.interp(time,summary['centers_seconds'],w)
    for i in range(12):
        for column,signal in enumerate((raw,normalized)):
            ax=axes[i,column];ax.plot(time,signal[i],lw=.6);ax.set_ylabel(str(i+1));twin=ax.twinx();twin.plot(time,a,color='red',alpha=.5,lw=.7);twin.set_ylim(0,max(a.max()*1.05,.02))
    axes[0,0].set_title('Raw mV + attention (descriptive alignment)');axes[0,1].set_title('Normalized model input + attention')
    for ax in axes[-1]:ax.set_xlabel('Seconds')
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

def profile(model,batches=(1,16,32,64,128),warmup=50,repeats=200,process_repetition=0,device='cpu'):
    """One process repetition. Caller isolates process and controls thermal state."""
    import torch,time,psutil
    from frozen_evaluation import count_conv_linear_macs
    model=model.to(device).eval();dev=torch.device(device);rows=[]
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize(dev)
    with torch.inference_mode():
        for batch in batches:
            x=torch.zeros((batch,12,1000),device=dev)
            for _ in range(warmup):model(x)
            sync()
            if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
            durations=[]
            for _ in range(repeats):
                sync();start=time.perf_counter();model(x);sync();durations.append(time.perf_counter()-start)
            median=float(np.median(durations));rows.append(dict(batch_size=batch,process_repetition=process_repetition,median_batch_seconds=median,p95_batch_seconds=float(np.quantile(durations,.95)),median_record_ms=1000*median/batch,records_per_second=batch/median,host_rss_bytes=psutil.Process().memory_info().rss,peak_allocated_bytes=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None,peak_reserved_bytes=torch.cuda.max_memory_reserved(dev) if dev.type=='cuda' else None,warmup=warmup,timed_batches=repeats,boundary='synchronized forward only; no loading/transfer'))
    lower=count_conv_linear_macs(model,device=device)
    # Profiler names expose functional adds/softmax/pooling that module hooks
    # miss. Zero profiler FLOPs mean uncounted, not zero computational cost.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
        with torch.inference_mode():model(torch.zeros((1,12,1000),device=dev))
        sync()
    ops=[dict(operator=e.key,calls=e.count,profiler_flops=int(e.flops or 0)) for e in prof.key_averages()]
    import platform
    environment=dict(device=str(dev),device_name=torch.cuda.get_device_name(dev) if dev.type=='cuda' else platform.processor(),torch_version=torch.__version__,cuda_build=torch.version.cuda,numpy_version=np.__version__,python=platform.python_version(),platform=platform.platform(),cpu_threads=torch.get_num_threads(),dtype='float32',input_shape='B x12x1000')
    return dict(environment=environment,latency=rows,conv_linear_lower_bound=lower,operators=ops,unsupported_or_uncounted=[e['operator'] for e in ops if e['profiler_flops']==0],complete_flop_total=False,warning='Hook Conv/Linear count is a lower bound. Profiler-covered FLOPs overlap it and must not be added to it; zero means uncounted.')
