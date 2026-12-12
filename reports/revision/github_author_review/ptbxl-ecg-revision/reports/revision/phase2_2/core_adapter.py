"""Narrow core adapter. Import uses no torch and never initializes CUDA.

Training and CPU preparation/verification execute in isolated subprocesses.
The pinned pilot controller supplies telemetry, tracking, cleanup and hashes.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

PILOT_SHA='591b938dbadd20e782e163d3a07a41559ff719704dd42be97386bc8079914d24'
SEEDS=[42,123,2024,3407,7777]
BATCHES=['core_batch1_ecgresnet_paired','core_batch2_reference_models']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def require(ok,message):
    if not ok:raise ValueError(message)

def read(p):return json.loads(Path(p).read_text())

def controller(path):
    require(sha(path)==PILOT_SHA,'pilot controller authentication')
    spec=importlib.util.spec_from_file_location('core_safety',path)
    ac=importlib.util.module_from_spec(spec);spec.loader.exec_module(ac)
    return ac

def cuda_free():
    t=sys.modules.get('torch')
    require(not (t and t.cuda.is_initialized()),'notebook CUDA context exists; kernel-only restart required')

def bound(work,ac):
    work=Path(work);cuda_free()
    require(read(work/'binding.json')==ac.scientific_binding(),'scientific binding changed')
    require(len(read(work/'deployment.json'))==32,'deployment inventory incomplete')
    for n,h in read(work/'deployment.json').items():require(sha(work/'repo'/ac.safe(n))==h,'deployment changed')
    for n,h in ac.CACHES.items():require(sha(work/'cache'/n)==h,'cache changed')
    return work

def schedule(manifests):
    jobs=[]
    for batch,m in zip(BATCHES,manifests):
        require(m['paired_counterbalance'] and len(m['jobs'])==10,'invalid core manifest')
        common=m['common']
        for k,v in dict(epochs=20,batch_size=16,lr=.001,weight_decay=.0001,scheduler='none',norm_mode='per_record_zscore',loss_mode='bce').items():
            require(common[k]==v,'scientific parameter changed: '+k)
        models=['ecg_resnet_gap','ecg_resnet_attention'] if batch==BATCHES[0] else ['xresnet1d','inceptiontime1d']
        for i,j in enumerate(m['jobs']):
            require(j['seed']==SEEDS[i//2] and j['model']==models[i%2] and j.get('shared_perm_group')==j['seed'],'job/model/seed ordering')
            if batch==BATCHES[0]:require(j.get('use_paired_ecgresnet_init') is True,'paired initialization missing')
            jobs.append({**j,'common':common,'batch':batch,'batch_index':i,'gpu':(i//2+i%2)%2,'pair':len(jobs)//2})
    require(len({j['run_id'] for j in jobs})==20,'duplicate run ids')
    return jobs

def cpu(mode,work,core,pilot,extra=()):
    cmd=[sys.executable,str(Path(__file__).resolve()),mode,str(work),str(core),str(pilot),*map(str,extra)]
    subprocess.run(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True,timeout=600)

def prepare(work,core,pilot):
    ac=controller(pilot);work=bound(work,ac);core=Path(core)
    require(not core.exists(),'preparation already exists; restore or inspect, never overwrite')
    cpu('--prepare',work,core,pilot)
    return pack(core/'prepared',core/'exports','prepared',ac)

def prepare_cpu(work,core,ac):
    work=bound(work,ac);core=Path(core);core.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(work/'repo'))
    from deployment.kaggle_phase2.kaggle_batch_runner import prepare_paired_controls
    import numpy as np
    manifests=[read(work/'repo/deployment/kaggle_phase2/manifests'/(b+'.json')) for b in BATCHES]
    jobs=schedule(manifests);dest=core/'prepared';dest.mkdir()
    # Prepare the complete lists before selecting any pair; one control set for all seeds.
    for m in manifests:prepare_paired_controls(m,dest/'controls',17084,20)
    for j in jobs:
        seed=j['seed'];j['perm']='controls/'+f'paired_perms_seed{seed}_n17084_ep20.npy'
        j['init']='controls/'+f'paired_backbone_init_seed{seed}.pt' if j.get('use_paired_ecgresnet_init') else ''
        perm=np.load(dest/j['perm'],allow_pickle=False)
        require(perm.shape==(20,17084) and all(np.array_equal(np.sort(row),np.arange(17084)) for row in perm),'invalid permutations')
    plan={'jobs':jobs,'binding':ac.scientific_binding(),'adapter_sha256':sha(__file__),'pilot_sha256':PILOT_SHA,
          'controls':{p.relative_to(dest).as_posix():sha(p) for p in (dest/'controls').iterdir() if p.is_file()},
          'manifest_sha256':{b:sha(work/'repo/deployment/kaggle_phase2/manifests'/(b+'.json')) for b in BATCHES}}
    ac.atomic(dest/'plan.json',plan)

def plan_check(core,ac,work=None):
    core=Path(core);plan=read(core/'prepared/plan.json')
    require(plan['adapter_sha256']==sha(__file__) and plan['pilot_sha256']==PILOT_SHA,'adapter binding changed')
    require(plan['binding']==ac.scientific_binding(),'plan scientific binding')
    for n,h in plan['controls'].items():require(sha(core/'prepared'/ac.safe(n))==h,'shared control changed')
    if work is not None:
        manifests=[read(Path(work)/'repo/deployment/kaggle_phase2/manifests'/(b+'.json')) for b in BATCHES]
        expected=schedule(manifests)
        require(len(plan['jobs'])==20,'plan job inventory')
        for actual,original in zip(plan['jobs'],expected):
            require({k:v for k,v in actual.items() if k not in ('init','perm')}==original,'plan schedule changed')
            require(actual['perm']==f"controls/paired_perms_seed{original['seed']}_n17084_ep20.npy",'permutation path')
            require(actual['init']==(f"controls/paired_backbone_init_seed{original['seed']}.pt" if original.get('use_paired_ecgresnet_init') else ''),'initialization path')
        for b in BATCHES:require(plan['manifest_sha256'][b]==sha(Path(work)/'repo/deployment/kaggle_phase2/manifests'/(b+'.json')),'manifest binding')
    return plan

def pack(source,exports,label,ac):
    source=Path(source);exports=Path(exports);exports.mkdir(exist_ok=True,parents=True)
    target=exports/(label+'_'+uuid.uuid4().hex+'.bin');tmp=target.with_suffix('.tmp')
    files={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()}
    require(files and 'CHECKSUMS.json' not in files,'invalid export source')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(source/n,n)
        z.writestr('CHECKSUMS.json',json.dumps(files,sort_keys=True))
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None,'export CRC')
        for n,h in files.items():require(hashlib.sha256(z.read(n)).hexdigest()==h,'export mismatch')
    os.replace(tmp,target);digest=sha(target)
    target.with_suffix('.bin.sha256').write_text(digest+'  '+target.name+'\n')
    return {'path':str(target),'sha256':digest}

def unpack(archive,digest,dest,ac):
    require(len(digest)==64 and set(digest.lower())<=set('0123456789abcdef'),'registered digest missing')
    ac.authenticated_extract(archive,digest,dest)
    manifest=read(Path(dest)/'CHECKSUMS.json')
    actual={p.relative_to(dest).as_posix() for p in Path(dest).rglob('*') if p.is_file()}
    require(actual==set(manifest)|{'CHECKSUMS.json'},'bundle inventory mismatch')
    for n,h in manifest.items():require(sha(Path(dest)/ac.safe(n))==h,'corrupt evidence')
    return manifest

def registry(core):return read(Path(core)/'registry.json') if (Path(core)/'registry.json').exists() else []

def verify_registry(core):
    core=Path(core);reg=registry(core)
    for i,entry in enumerate(reg):
        require(entry['pair']==i and entry['plan_sha256']==sha(core/'prepared/plan.json'),'registry binding/order')
        receipt=read(core/'receipts'/f'{i:02d}.json')
        require(receipt['bundle_sha256']==entry['bundle_sha256'],'external receipt changed')
        pair=core/'pairs'/f'{i:02d}'
        for n,h in receipt['files'].items():require(sha(pair/n)==h,'preserved experiment changed')
        result=read(pair/'result.json')
        require(result['status']=='success' and result['previous_registry']==reg[:i],'registry predecessor changed')
    return reg

def restore_prepared(work,core,pilot,archive,digest):
    ac=controller(pilot);bound(work,ac);core=Path(core)
    stage=core/('restore_'+uuid.uuid4().hex);unpack(archive,digest,stage,ac)
    for p in stage.rglob('*'):
        if p.is_file() and p.name!='CHECKSUMS.json':
            dst=core/'prepared'/p.relative_to(stage)
            require(not dst.exists() or sha(dst)==sha(p),'prepared restore collision')
    for p in stage.rglob('*'):
        if p.is_file() and p.name!='CHECKSUMS.json':
            dst=core/'prepared'/p.relative_to(stage);dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():shutil.copy2(p,dst)
    plan_check(core,ac,work);ac.atomic(core/'prepared_receipt.json',{'sha256':digest,'plan_sha256':sha(core/'prepared/plan.json')})

def verify_run(run,job,plan,core,reference,dataset_digest):
    """CPU subprocess only; load trusted own checkpoints after sidecar checks."""
    import numpy as np
    from src.phase2.checkpoint_compat import load_trusted_resume_bundle,load_pure_state_dict_secure
    from src.phase2.trainer import find_optimal_thresholds_dt01
    from sklearn.metrics import roc_auc_score
    run=Path(run);m=read(run/'COMPLETED.json')
    expected={k:job['common'][k] for k in ('epochs','batch_size','lr','weight_decay','scheduler','norm_mode','loss_mode')}
    expected.update(model=job['model'],seed=job['seed'],status='completed',is_pilot_only=False,synthetic_only=False)
    for k,v in expected.items():require(m.get(k)==v,'core marker mismatch '+k)
    require(str(m.get('device','')).startswith('cuda'),'core run was not a GPU run')
    hashes={}
    for line in (run/'artifact_checksums.sha256').read_text().splitlines():
        h,n=line.split(None,1);require(n not in hashes and Path(n).name==n,'unsafe artifact manifest')
        require(sha(run/n)==h,'artifact corrupted');hashes[n]=h
    for n in ['COMPLETED.json','best_model.pth','last_checkpoint.pth']:
        require(sha(run/n)==(run/(n+'.sha256')).read_text().split()[0],'sidecar mismatch')
    required={'best_model.pth','best_val_probs.npz','training_history.csv','last_checkpoint.pth'}
    for ep in map(int,job['common']['snapshot_epochs'].split(',')):
        required.update({f'epoch_{ep}_model.pth',f'epoch_{ep}_best_so_far.pth',f'epoch_{ep}_val_probs.npz'})
        for suffix in ['model','best_so_far']:
            n=f'epoch_{ep}_{suffix}.pth';require(sha(run/n)==(run/(n+'.sha256')).read_text().split()[0],'snapshot sidecar')
            load_pure_state_dict_secure(run/n,map_location='cpu')
    require(required<=set(hashes),'required artifacts missing')
    for n,k in [('best_model.pth','best_ckpt_sha256'),('best_val_probs.npz','best_val_probs_sha256'),('training_history.csv','history_csv_sha256')]:require(hashes[n]==m[k],'marker hash')
    with (run/'training_history.csv').open() as f:history=list(csv.DictReader(f))
    require(len(history)==len(m['epoch_timings'])==20,'twenty epochs required')
    for ep,(row,timing) in enumerate(zip(history,m['epoch_timings']),1):
        require(int(row['epoch'])==timing['epoch']==ep,'noncontiguous epochs')
        require(all(row[k]==str(v) for k,v in timing.items()),'marker/history mismatch')
        require(timing['optimizer_steps_cumulative']==ep*1068,'optimizer steps')
        for k in ['train_loss','val_loss','val_macro_auroc','val_macro_ap','val_macro_f1_05','lr','train_time_sec','val_time_sec','epoch_time_sec','peak_gpu_mem_mb','host_rss_mb','cpu_util_pct']:
            require(math.isfinite(float(row[k])) and float(row[k])>=0,'invalid learning curve/telemetry')
        require(float(row['train_time_sec'])>0 and float(row['val_time_sec'])>0,'missing duration')
    ck=load_trusted_resume_bundle(run/'last_checkpoint.pth',map_location='cpu')
    require(ck['epoch']==20 and ck['optimizer_steps_cumulative']==21360 and m['optimizer_steps_cumulative']==21360,'final steps')
    require(ck['history']==m['epoch_timings'] and ck['dataset_manifest']==dataset_digest,'dataset/history provenance')
    cfg=ck['config']
    for k,v in expected.items():
        if k in ['status','is_pilot_only']:continue
        require(cfg.get(k)==v,'realized config '+k)
    require(cfg['is_pilot'] is False and not cfg['nondeterministic'] and cfg['eval_batch_size']==128,'evaluation configuration')
    require(cfg['cpu_threads']==2 and cfg['io_workers']==4 and cfg['snapshot_epochs']==job['common']['snapshot_epochs'],'worker/snapshot configuration')
    opt=ck['optimizer_state_dict']
    require(opt['state'] and all(float(s['step'])==21360 for s in opt['state'].values()),'realized Adam steps')
    require(all(g['lr']==.001 and g['weight_decay']==.0001 and tuple(g['betas'])==(.9,.999) and g['eps']==1e-8 for g in opt['param_groups']),'realized optimizer parameters')
    require(ck['scheduler_state_dict'] is None,'unexpected scheduler state')
    require(cfg['perm_sha256']==plan['controls'][job['perm']],'realized permutation hash')
    require(cfg['init_weights_sha256']==(plan['controls'][job['init']] if job['init'] else ''),'realized initialization hash')
    best=m['best_epoch'];require(best==ck['best_epoch'] and 1<=best<=20,'best checkpoint epoch')
    marked=[int(row['epoch']) for row in history if row['is_best']=='True'];require(marked and marked[-1]==best,'selection history')
    require(abs(float(history[best-1]['val_macro_auroc'])-max(float(r['val_macro_auroc']) for r in history))<=1e-6,'validation best selection')
    load_pure_state_dict_secure(run/'best_model.pth',map_location='cpu')
    for n in ['best_val_probs.npz']+[f'epoch_{ep}_val_probs.npz' for ep in map(int,job['common']['snapshot_epochs'].split(','))]:
        with np.load(run/n,allow_pickle=False) as z:
            require(np.array_equal(z['ecg_ids'],reference[0]) and np.array_equal(z['targets'],reference[1]),'validation identity')
            require(z['probs'].shape==(2146,5) and np.isfinite(z['probs']).all() and ((z['probs']>=0)&(z['probs']<=1)).all(),'prediction probabilities')
            if n=='best_val_probs.npz':
                require(z['thresholds'].shape==(5,) and np.isfinite(z['thresholds']).all() and ((z['thresholds']>=.05)&(z['thresholds']<=.95)).all(),'threshold bounds')
                require(not bool(z['is_pilot_only']) and np.allclose(z['thresholds'],find_optimal_thresholds_dt01(z['targets'],z['probs']),rtol=0,atol=1e-7),'validation thresholds')
                require(np.allclose([m['val_thresholds_dt01'][k] for k in ['NORM','STTC','CD','MI','HYP']],z['thresholds'],rtol=0,atol=1e-7),'threshold marker mismatch')
                auc=roc_auc_score(z['targets'],z['probs'],average='macro')
                require(abs(auc-m['best_val_macro_auroc'])<1e-6 and abs(auc-ck['best_val_macro_auroc'])<1e-6,'validation AUROC provenance')
    return {'run_id':job['run_id'],'epochs':20,'steps':21360,'best_epoch':best,'completed_sha256':sha(run/'COMPLETED.json')}

def verify_pair_cpu(work,core,ac,index):
    import numpy as np
    work=bound(work,ac);sys.path.insert(0,str(work/'repo'))
    from src.phase2.checkpoint_compat import compute_dataset_manifest_digest
    plan=plan_check(core,ac,work);arrays=[]
    for name in ac.CACHES:
        with np.load(work/'cache'/name,allow_pickle=False) as z:arrays.append((z['ecg_ids'].copy(),z['Y'].copy()))
    tr,va=arrays
    ds=compute_dataset_manifest_digest(tr[0],tr[1],va[0],va[1],'per_record_zscore')
    results=[verify_run(Path(core)/'pairs'/f'{index:02d}'/'runs'/j['run_id'],j,plan,core,va,ds) for j in plan['jobs'][2*index:2*index+2]]
    validation=Path(core)/'pairs'/f'{index:02d}'/'validation.json'
    if validation.exists():require(read(validation)==results,'existing validation changed')
    else:ac.atomic(validation,results)

def run_pair(work,core,pilot,index,accepted=False,authorized=False):
    require(accepted is True and authorized is True,'explicit pilot acceptance AND core authorization required')
    ac=controller(pilot);work=bound(work,ac);core=Path(core);plan=plan_check(core,ac,work)
    d=read(core/'linux_diagnostic.json')
    require(d.get('status')=='passed' and d.get('pilot_sha256')==PILOT_SHA and d.get('adapter_sha256')==sha(__file__),'adapter diagnostic required')
    diagnostic=read(core/'linux_cleanup_diagnostic.json')
    require(diagnostic['status']=='passed' and diagnostic['module_sha256']==PILOT_SHA,'current Linux diagnostic required')
    require(sys.platform.startswith('linux'),'Kaggle Linux required')
    reg=verify_registry(core);require(index==len(reg) and 0<=index<10,'previous pair must be externally authenticated')
    require((core/'prepared_receipt.json').exists(),'prepared controls must be externally authenticated')
    require(read(core/'prepared_receipt.json')['plan_sha256']==sha(core/'prepared/plan.json'),'prepared receipt binding')
    pair=core/'pairs'/f'{index:02d}';pair.mkdir(parents=True,exist_ok=False) # never retry an existing attempt
    result={'status':'failed','pair':index,'plan_sha256':sha(core/'prepared/plan.json'),'previous_registry':reg,'worker_launch_count':0,'training_authorized':True}
    processes=[];logs=[];tracker=None;started=None;ended=None
    try:
        ac.process_absence('W2');ac.process_absence('W3')
        tracker=ac.WorkerTracker()
        with (pair/'telemetry.jsonl').open('x') as tel:
            start=time.monotonic();stable=0
            while stable<5:
                require(tracker.error is None,'process tracking failed during readiness')
                require(time.monotonic()-start<180,'65 C readiness timeout')
                s=ac.sample();ok=ac.safe_sample(s,65,[0,1]);stable=stable+1 if ok else 0
                tel.write(json.dumps(dict(phase='readiness',time=time.time(),sample=s))+'\n');tel.flush();os.fsync(tel.fileno())
                print('Readiness',stable,'/5',s,flush=True)
                require(time.monotonic()-start<180,'65 C readiness timeout')
                if stable<5:time.sleep(min(30,max(0,180-(time.monotonic()-start))))
            result['cooling_seconds']=time.monotonic()-start;started=time.monotonic()
            tracker.scan();require(tracker.error is None,'process tracking failed before launch')
            for job in plan['jobs'][2*index:2*index+2]:
                require(tracker.error is None,'process tracking failed before launch')
                cmd=worker_command(work,core,pair,job)
                ac.atomic(pair/(job['run_id']+'_command.json'),cmd)
                f=(pair/(job['run_id']+'.log')).open('x');logs.append(f)
                p=subprocess.Popen(cmd,cwd=work/'repo',stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(job['gpu']),'STAGE_B_WORKER_TOKEN':tracker.token,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})
                processes.append(p);tracker.add(p);result['worker_launch_count']+=1
            offsets={}
            while True:
                require(tracker.error is None,'process tracking failed')
                s=ac.sample();ac.safe_sample(s)
                tel.write(json.dumps(dict(phase='execution',time=time.time(),sample=s))+'\n');tel.flush();os.fsync(tel.fileno())
                for log in logs:
                    with open(log.name) as f:f.seek(offsets.get(log.name,0));print(f.read(),end='',flush=True);offsets[log.name]=f.tell()
                codes=[p.poll() for p in processes];require(all(v in (None,0) for v in codes),'worker failed')
                if all(v==0 for v in codes):break
                require(time.monotonic()-started<24*3600,'24-hour operational watchdog')
                time.sleep(2)
        ended=time.monotonic()
        with tracker.lock:result['worker_identities']=[{'pid':p,'created':t} for p,t in tracker.identities.items()]
        ac.cleanup(processes,tracker);result['cleanup_verified']=True;tracker=None
        cpu('--verify',work,core,pilot,[index]);result['status']='success'
    except BaseException as e:result['error']=repr(e)
    finally:
        if tracker is not None:
            try:
                with tracker.lock:result['worker_identities']=[{'pid':p,'created':t} for p,t in tracker.identities.items()]
            except BaseException as e:result.update(status='failed',tracking_error=repr(e))
        if tracker is not None or not result.get('cleanup_verified'):
            try:ac.cleanup(processes,tracker);result['cleanup_verified']=True
            except BaseException as e:result.update(status='failed',cleanup_verified=False,cleanup_error=repr(e))
        for f in logs:
            try:f.close()
            except BaseException as e:result.update(status='failed',log_close_error=repr(e))
        result['execution_wall_seconds']=None if started is None else (ended if ended is not None else time.monotonic())-started
        ac.atomic(pair/'result.json',result)
        try:
            bundle=pack(pair,core/'exports',f'pair{index:02d}',ac)
            ac.atomic(core/f'pair{index:02d}_export.json',bundle)
            print('EXPORT',bundle,flush=True)
        except BaseException as e:
            ac.atomic(core/f'pair{index:02d}_export_error.json',{'error':repr(e)})
    require(result['status']=='success','pair stopped; preserve export, no automatic retry: '+json.dumps(result))
    return read(core/f'pair{index:02d}_export.json')

def worker_command(work,core,pair,j):
    cfg=j['common'];cmd=[sys.executable,str(Path(work)/'repo/src/phase2/trainer.py'),'--model',j['model'],'--out_dir',str(Path(pair)/'runs'/j['run_id']),'--seed',str(j['seed'])]
    for key in ['epochs','batch_size','lr','weight_decay','scheduler','norm_mode','loss_mode','snapshot_epochs']:cmd += ['--'+key,str(cfg[key])]
    cmd+=['--cpu_threads','2','--io_workers','4','--data_dir',read(Path(work)/'data.json')['dataset'],'--cache_dir',str(Path(work)/'cache'),'--perm_path',str(Path(core)/'prepared'/j['perm']),'--keep_last_checkpoint']
    if j['init']:cmd+=['--init_weights_path',str(Path(core)/'prepared'/j['init'])]
    return cmd # no --resume: incomplete attempts always block automatic retries

def restore_pair(work,core,pilot,archive,digest):
    ac=controller(pilot);bound(work,ac);core=Path(core);plan=plan_check(core,ac,work)
    stage=core/('restore_'+uuid.uuid4().hex);manifest=unpack(archive,digest,stage,ac)
    result=read(stage/'result.json');index=result['pair'];reg=verify_registry(core)
    require(isinstance(index,int) and 0<=index<10,'pair index')
    require(result['plan_sha256']==sha(core/'prepared/plan.json'),'wrong experiment plan')
    require(result['previous_registry']==reg and index==len(reg),'registry chain/order mismatch')
    target=core/'pairs'/f'{index:02d}'
    for n,h in manifest.items():require(not (target/n).exists() or sha(target/n)==h,'pair restore collision')
    for n in manifest:
        dst=target/n;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(stage/n,dst)
    if result['status']!='success':return {'status':'failed_evidence_restored','retry_authorized':False}
    require(result['cleanup_verified'],'cleanup missing')
    require(result['worker_launch_count']==2 and math.isfinite(result['execution_wall_seconds']) and result['execution_wall_seconds']>0,'execution provenance')
    require({p.name for p in (target/'runs').iterdir()}=={j['run_id'] for j in plan['jobs'][2*index:2*index+2]},'pair run inventory')
    samples=[json.loads(line) for line in (target/'telemetry.jsonl').read_text().splitlines()]
    require(any(s['phase']=='execution' for s in samples),'execution telemetry missing')
    for s in samples:ac.safe_sample(s['sample'])
    cpu('--verify',work,core,pilot,[index])
    ac.atomic(core/'receipts'/f'{index:02d}.json',{'bundle_sha256':digest,'files':manifest})
    reg.append({'pair':index,'bundle_sha256':digest,'plan_sha256':result['plan_sha256']})
    ac.atomic(core/'registry.json',reg)
    return reg

def diagnostics(work,core,pilot):
    ac=controller(pilot);bound(work,ac)
    result=ac.linux_cleanup_diagnostic(Path(core))
    require(result['status']=='passed','Linux cleanup diagnostic failed')
    ac.atomic(Path(core)/'linux_diagnostic.json',{'adapter_sha256':sha(__file__),'pilot_sha256':PILOT_SHA,'status':'passed'})

def export_failure(core,index,pilot):
    """Export only. Never clears the exclusive attempt directory or retries."""
    ac=controller(pilot);core=Path(core);pair=core/'pairs'/f'{index:02d}'
    require(pair.is_dir(),'attempt absent')
    return pack(pair,core/'exports',f'pair{index:02d}_audit',ac)

if __name__=='__main__':
    mode,work,core,pilot,*extra=sys.argv[1:];ac=controller(pilot)
    if mode=='--prepare':prepare_cpu(Path(work),Path(core),ac)
    elif mode=='--verify':verify_pair_cpu(Path(work),Path(core),ac,int(extra[0]))
    else:raise ValueError('unsupported CPU mode')
