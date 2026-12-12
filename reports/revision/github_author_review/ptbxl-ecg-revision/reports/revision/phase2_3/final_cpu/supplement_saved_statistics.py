"""Additional reviewer-direct contrasts from saved validation arrays only."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import analyze_saved_validation as base
from fast_bootstrap import scores


def main():
    base.deadline()
    rows=list(csv.DictReader((HERE/'CONSUMED_PREDICTION_BINDINGS.csv').open()))
    cohort={}
    for r in rows:
        cohort.setdefault(r['group'],{})[int(r['seed'])]=base.payload(base.ROOT/r['prediction'],r['prediction_sha256'])
    ref=cohort['GMP'][42];y=ref['targets'];ids=ref['ecg_ids']
    meta=base.load_fold9_metadata(base.ROOT/'data/ptbxl/ptbxl_database.csv',ids)
    patients=np.array([meta[int(i)]['patient_id'] for i in ids])
    _,inv,counts=base.accepted.patient_weights(patients,base.REPS,base.BOOT_SEED)
    macro={};hyp={}
    for group in base.GROUPS:
        macro[group]=[];hyp[group]=[]
        for seed in base.SEEDS:
            base.deadline();a=cohort[group][seed];base.accepted.aligned(a,ref)
            p=a['probs'];t=a['thresholds'];md=[];hd=[]
            for start in range(0,base.REPS,64):
                w=counts[start:start+64,inv].astype(float)
                if group in ('GMP','Attention_control'):md.append(scores(y,p,w,t))
                h=scores(y[:,4:5],p[:,4:5],w,t[4:5])
                hd.append(np.column_stack((base.accepted.binary_draws(y[:,4],p[:,4],t[4],w),h[:,1:])))
            if md:macro[group].append(np.concatenate(md))
            hyp[group].append(np.concatenate(hd))
    existing=list(csv.DictReader((HERE/'FOLD9_RUN_METRICS.csv').open()))
    hmetrics=list(csv.DictReader((HERE/'FOLD9_CLASS_METRICS.csv').open()))
    new=[]
    for j,name in enumerate(('macro_auroc','macro_ap','macro_f1')):
        d=np.array([float(next(r for r in existing if r['group']=='GMP' and int(r['seed'])==s)[name])-float(next(r for r in existing if r['group']=='Attention_control' and int(r['seed'])==s)[name]) for s in base.SEEDS])
        draws=np.mean(macro['GMP'],axis=0)[:,j]-np.mean(macro['Attention_control'],axis=0)[:,j]
        test=base.accepted.sign_flip(d)
        new.append(dict(variant='GMP',control='Attention_control',metric=name,seed_sd=test['sd'],exact_sign_flip_p=test['p'],**base.accepted.interval(draws,d.mean()),interpretation='reviewer-direct pooling comparison; descriptive selection-biased Fold9'))
    base.write_csv('FOLD9_GMP_VS_ATTENTION_CLUSTERED_CI.csv',new)
    hrows=[]
    for variant,control in [('GMP','GAP_control'),('GMP','Attention_control'),('fixed_mV','Attention_control')]:
        for j,name in enumerate(('sensitivity','specificity','precision','ap','f1')):
            d=np.array([float(next(r for r in hmetrics if r['group']==variant and int(r['seed'])==s and r['diagnostic_class']=='HYP')[name])-float(next(r for r in hmetrics if r['group']==control and int(r['seed'])==s and r['diagnostic_class']=='HYP')[name]) for s in base.SEEDS])
            draws=np.mean(hyp[variant],axis=0)[:,j]-np.mean(hyp[control],axis=0)[:,j]
            test=base.accepted.sign_flip(d)
            hrows.append(dict(variant=variant,control=control,metric=name,seed_sd=test['sd'],exact_sign_flip_p=test['p'],**base.accepted.interval(draws,d.mean())))
    base.write_csv('FOLD9_HYP_PAIRED_FIVE_SEED_CLUSTERED_CI.csv',hrows)
    iso=list(csv.DictReader((HERE/'FOLD9_HYP_PER_SEED_CLUSTERED_CI.csv').open()))
    summary=[]
    for group in base.GROUPS:
        points=[float(r['observed']) for r in iso if r['group']==group and r['subgroup']=='isolated_HYP' and r['metric']=='sensitivity']
        summary.append(dict(group=group,metric='isolated_HYP_sensitivity',seeds=5,records=64,patients=62,mean=np.mean(points),sd=np.std(points,ddof=1),minimum=min(points),maximum=max(points),specificity=None,limitation='Positive-only subgroup: specificity undefined; precision1 is conditional and not cohort-wide PPV; AP not interpreted'))
    base.write_csv('FOLD9_ISOLATED_HYP_SUMMARY.csv',summary)
    calibration=list(csv.DictReader((HERE/'FOLD9_CALIBRATION.csv').open()))
    delta=[]
    for variant,control in [('GMP','GAP_control'),('fixed_mV','Attention_control')]:
        for name in base.CLASSES:
            for metric in ('brier','ece'):
                ds=np.array([float(next(r for r in calibration if r['group']==variant and int(r['seed'])==s and r['diagnostic_class']==name)[metric])-float(next(r for r in calibration if r['group']==control and int(r['seed'])==s and r['diagnostic_class']==name)[metric]) for s in base.SEEDS])
                result=base.accepted.sign_flip(ds)
                delta.append(dict(variant=variant,control=control,diagnostic_class=name,metric=metric,mean_delta=result['mean'],sd_delta=result['sd'],exact_sign_flip_p=result['p'],inference_status='descriptive; no confirmatory multiplicity or superiority claim'))
    base.write_csv('FOLD9_PAIRED_CALIBRATION.csv',delta)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bins=list(csv.DictReader((HERE/'FOLD9_RELIABILITY_BINS.csv').open()))
    for group in base.GROUPS:
        fig,axes=plt.subplots(1,5,figsize=(14,3),sharex=True,sharey=True)
        for ax,name in zip(axes,base.CLASSES):
            ax.plot([0,1],[0,1],'--',color='grey',linewidth=1)
            for seed in base.SEEDS:
                b=[r for r in bins if r['group']==group and r['diagnostic_class']==name and int(r['seed'])==seed and int(r['n'])>0]
                ax.plot([float(r['confidence']) for r in b],[float(r['frequency']) for r in b],'.-',linewidth=.9,label=str(seed))
            ax.set(title=name,xlim=(0,1),ylim=(0,1),xlabel='Mean probability')
        axes[0].set_ylabel('Observed frequency');axes[-1].legend(title='Seed',fontsize=6)
        fig.suptitle(group+': selection-biased Fold9 validation;10 equal-width bins',fontsize=10)
        fig.tight_layout();fig.savefig(HERE/(group+'_RELIABILITY.png'),dpi=300);fig.savefig(HERE/(group+'_RELIABILITY.svg'));plt.close(fig)
    base.write_json('SUPPLEMENTAL_ANALYSIS_PROVENANCE.json',dict(status='PASS',script_sha256=base.sha(__file__),waveform_reads=0,training=False,inference=False,fold10=False,bootstrap_replicates=base.REPS,bootstrap_seed=base.BOOT_SEED,patient_resampling_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),new_contrasts=new))
    print('PASS:3GMP-AttentionmacroCIs;15pairedHYPintervals;20calibrationdeltas;4reliabilityfigures;noinference',flush=True)


if __name__=='__main__':main()
