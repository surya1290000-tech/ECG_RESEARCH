"""Array-only statistics. Thresholds are inputs; this module never fits them."""
import itertools,hashlib
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
from integrity import require
from protocol import SEEDS,CLASSES
from fast_bootstrap import scores

def aligned(payload,reference=None):
    ids,y,p,t=(np.asarray(payload[k]) for k in ('ecg_ids','targets','probs','thresholds'))
    require(ids.ndim==1 and len(np.unique(ids))==len(ids) and len(ids)==len(y),'ECG identity')
    require(y.shape==p.shape==(len(ids),5) and np.isin(y,[0,1]).all(),'target dimensions')
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'probabilities')
    require(t.shape==(5,) and np.isfinite(t).all() and ((t>=.05)&(t<=.95)).all(),'frozen thresholds')
    if reference is not None:require(np.array_equal(ids,reference['ecg_ids']) and np.array_equal(y,reference['targets']),'ECG/target alignment')
    return ids,y,p,t

def metric_vector(y,p,t):return scores(y,p,np.ones((1,len(y))),t)[0]

def sign_flip(d):
    d=np.asarray(d,float);require(d.shape==(5,) and np.isfinite(d).all(),'five paired seeds required')
    patterns=np.array(list(itertools.product([-1,1],repeat=5)))
    observed=abs(d.mean());null=abs((patterns*d).mean(1))
    return dict(differences=d.tolist(),mean=float(d.mean()),sd=float(d.std(ddof=1)),p=float(np.mean(null>=observed-1e-15)),patterns=32,assumption='symmetric paired differences',sign='A_minus_B')

def holm(p):
    p=np.asarray(p,float);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return out.tolist()

def patient_weights(patients,reps=2000,seed=20241214):
    patients=np.asarray(patients);require(patients.ndim==1 and len(patients)>1 and all(str(x) not in ('None','nan','') for x in patients),'patient IDs')
    unique,inv=np.unique(patients,return_inverse=True);require(len(unique)>1,'patient clusters')
    rng=np.random.default_rng(seed)
    counts=np.array([np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique)) for _ in range(reps)],dtype=np.int32)
    return unique,inv,counts

def interval(draws,observed,confidence=.95):
    v=np.asarray(draws);v=v[np.isfinite(v)];valid=len(v)
    result=dict(observed=float(observed) if np.isfinite(observed) else None,requested=len(draws),valid=valid,confidence=confidence)
    if valid<.95*len(draws):return dict(result,ci_low=None,ci_high=None,status='sparse/undefined')
    lo,hi=np.quantile(v,[(1-confidence)/2,1-(1-confidence)/2]);return dict(result,ci_low=float(lo),ci_high=float(hi),status='estimable')

def aggregate_bootstrap(a,b,patients,reps=2000,seed=20241214):
    require(set(a)==set(b)==set(SEEDS),'exact five seeds')
    ref=a[SEEDS[0]];ids,y,_,_=aligned(ref);require(len(patients)==len(y),'patient alignment')
    unique,inv,counts=patient_weights(patients,reps,seed);draws=np.zeros((reps,3));observed=[]
    for s in SEEDS:
        _,_,pa,ta=aligned(a[s],ref);_,_,pb,tb=aligned(b[s],ref)
        observed.append(metric_vector(y,pa,ta)-metric_vector(y,pb,tb))
        for start in range(0,reps,64):
            w=counts[start:start+64,inv].astype(float)
            draws[start:start+64]+=(scores(y,pa,w,ta)-scores(y,pb,w,tb))/5
    observed=np.array(observed)
    return dict(patients=len(unique),resampling_sha256=hashlib.sha256(counts.tobytes()).hexdigest(),seed=seed,
        rows=[dict(metric=name,patient_ci=interval(draws[:,i],observed[:,i].mean()),familywise_ci=interval(draws[:,i],observed[:,i].mean(),1-.05/3),seed_test=sign_flip(observed[:,i])) for i,name in enumerate(('macro_auroc','macro_ap','macro_f1'))])

def calibration(y,p,bins=10):
    rows=[]
    for c,name in enumerate(CLASSES):
        bucket=np.minimum((p[:,c]*bins).astype(int),bins-1);table=[];ece=0.
        for k in range(bins):
            mask=bucket==k;n=int(mask.sum());conf=float(p[mask,c].mean()) if n else None;freq=float(y[mask,c].mean()) if n else None
            if n:ece+=n/len(y)*abs(conf-freq)
            table.append(dict(bin=k,n=n,confidence=conf,frequency=freq))
        rows.append(dict(diagnostic_class=name,brier=float(np.mean((y[:,c]-p[:,c])**2)),ece=ece,bins=table))
    return rows

def binary_draws(y,p,t,w):
    pred=p>=t;y=y.astype(bool)
    counts=np.stack([pred&y,pred&~y,~pred&y,~pred&~y],1).astype(float)
    v=w@counts;tp,fp,fn,tn=v.T
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([tp/(tp+fn),tn/(tn+fp),tp/(tp+fp)],1)

def eligible(y,patients):
    pos=len(np.unique(patients[y==1]));neg=len(np.unique(patients[y==0]));n=len(np.unique(patients))
    return dict(patients=n,positive_patients=pos,negative_patients=neg,eligible=n>=50 and pos>=20 and neg>=20)

def subgroup_ci(y,p,t,patients,reps=2000,seed=20241214):
    """One diagnostic class; fixed threshold. Sparse data keep point estimates."""
    patient=np.asarray(patients);e=eligible(y,patient);obs=binary_draws(y,p,t,np.ones((1,len(y))))[0]
    if not len(y):return dict(e,records=0,status='empty',metrics={})
    metrics={n:dict(observed=float(x) if np.isfinite(x) else None,ci_low=None,ci_high=None) for n,x in zip(('sensitivity','specificity','precision'),obs)}
    # Always report denominators and record-level Wilson intervals separately.
    from frozen_evaluation import wilson_interval
    pred=p>=t;tp=int(np.sum((y==1)&pred));fn=int(np.sum((y==1)&~pred));tn=int(np.sum((y==0)&~pred));fp=int(np.sum((y==0)&pred))
    wilson={k:list(wilson_interval(a,n)) if n else [None,None] for k,a,n in [('sensitivity',tp,tp+fn),('specificity',tn,tn+fp),('precision',tp,tp+fp)]}
    if len(np.unique(patient))>1:
        _,inv,counts=patient_weights(patient,reps,seed);draw=[];auc=[];ap=[]
        for start in range(0,reps,64):
            w=counts[start:start+64,inv].astype(float);draw.append(binary_draws(y,p,t,w))
            # scores supports arbitrary class count and tie-aware weighted metrics.
            if e['eligible']:
                s=scores(y[:,None],p[:,None],w,[t]);auc.extend(s[:,0]);ap.extend(s[:,1])
        draw=np.concatenate(draw)
        metrics={name:interval(draw[:,i],obs[i]) for i,name in enumerate(('sensitivity','specificity','precision'))}
        if e['eligible']:
            metrics['auroc']=interval(auc,roc_auc_score(y,p));metrics['average_precision']=interval(ap,average_precision_score(y,p))
    return dict(e,records=len(y),tp=tp,fp=fp,tn=tn,fn=fn,metrics=metrics,record_wilson=wilson,wilson_limitation='records; ignores patient dependence',status='eligible' if e['eligible'] else 'sparse: no discrimination CI/ranking')

def groups(meta,y):
    age=[]
    for value in meta['age']:
        try:
            x=float(value);age.append('unknown' if not np.isfinite(x) else 'suppressed' if x==300 else '<45' if x<45 else '45-64' if x<65 else '65-79' if x<80 else '>=80')
        except (ValueError,TypeError):age.append('unknown')
    age=np.array(age);sex=np.array([str(x) if x is not None and str(x) not in ('','nan') else 'unknown' for x in meta['sex']]);out={}
    for key,v in [('age',age),('sex',sex)]:
        for k in sorted(set(v)):out[key+':'+k]=v==k
    for bits in itertools.product((0,1),repeat=5):out['diagnostic:'+''.join(map(str,bits))]=(y==bits).all(1)
    out['isolated_HYP']=(y[:,4]==1)&(y[:,:4].sum(1)==0)
    return out

def reliability_figure(rows,path):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,5,figsize=(15,3))
    for ax,r in zip(axes,rows):
        b=[b for b in r['bins'] if b['n']];ax.plot([x['confidence'] for x in b],[x['frequency'] for x in b],'o-');ax.plot([0,1],[0,1],'--');ax.set(title=r['diagnostic_class'],xlabel='Mean predicted probability',ylabel='Observed frequency',xlim=(0,1),ylim=(0,1))
    fig.tight_layout();fig.savefig(path,dpi=200);plt.close(fig)
