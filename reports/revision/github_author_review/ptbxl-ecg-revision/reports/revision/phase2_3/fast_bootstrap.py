"""Exact patient resampling with vectorized weighted tie-aware AUROC/AP/F1."""
import numpy as np

def scores(y,p,w,thresholds):
    values=[]
    for c in range(y.shape[1]):
        order=np.argsort(-p[:,c],kind='stable'); q=p[order,c]; label=y[order,c]
        starts=np.r_[0,np.flatnonzero(q[1:]!=q[:-1])+1]
        pos=np.add.reduceat(w[:,order]*label,starts,axis=1)
        neg=np.add.reduceat(w[:,order]*(1-label),starts,axis=1)
        cp=pos.cumsum(1);cn=neg.cumsum(1);P=cp[:,-1];N=cn[:,-1]
        with np.errstate(divide='ignore',invalid='ignore'):
            auc=(pos*(N[:,None]-cn+.5*neg)).sum(1)/(P*N)
            ap=(pos*cp/np.maximum(cp+cn,1)).sum(1)/P
        pred=p[:,c]>=thresholds[c]
        tp=(w*(y[:,c]*pred)).sum(1);fp=(w*((1-y[:,c])*pred)).sum(1);fn=(w*(y[:,c]*(~pred))).sum(1)
        f1=2*tp/np.maximum(2*tp+fp+fn,1)
        values.append(np.stack([auc,ap,f1],1))
    return np.mean(values,axis=0)

def bootstrap(y,a,b,patients,thresholds_a,thresholds_b,replicates=2000,seed=42):
    y=np.asarray(y);a=np.asarray(a);b=np.asarray(b)
    if y.shape!=a.shape or y.shape!=b.shape or y.ndim!=2 or y.shape[1]!=5:raise ValueError('alignment')
    if not np.isin(y,[0,1]).all() or not all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in (a,b)):raise ValueError('probabilities')
    for t in (thresholds_a,thresholds_b):
        if np.shape(t)!=(5,) or not np.isfinite(t).all() or (np.asarray(t)<0).any() or (np.asarray(t)>1).any():raise ValueError('thresholds')
    unique,inv=np.unique(patients,return_inverse=True)
    if len(inv)!=len(y):raise ValueError('patient alignment')
    rng=np.random.default_rng(seed);draws=[]
    for start in range(0,replicates,128):
        counts=np.array([np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))
                         for _ in range(min(128,replicates-start))])
        w=counts[:,inv].astype(float)
        draws.append(scores(y,a,w,thresholds_a)-scores(y,b,w,thresholds_b))
    draws=np.concatenate(draws);observed=(scores(y,a,np.ones((1,len(y))),thresholds_a)-scores(y,b,np.ones((1,len(y))),thresholds_b))[0]
    result=[]
    for j,metric in enumerate(('macro_auroc','macro_ap','macro_f1')):
        v=draws[:,j];v=v[np.isfinite(v)]
        if len(v)<.95*replicates:raise ValueError('too many undefined draws')
        lo,hi=np.quantile(v,[.025,.975]);result.append(dict(metric=metric,observed=float(observed[j]),ci_low=float(lo),ci_high=float(hi),requested=replicates,valid=len(v),patients=len(unique),bootstrap_seed=seed,sign='A_minus_B'))
    return result

def hyp_intervals(y,p,patients,threshold,replicates=2000,seed=42):
    """Within-subgroup patient bootstrap; undefined ratios stay undefined."""
    ids,inv=np.unique(patients,return_inverse=True);y=np.asarray(y,dtype=bool);pred=np.asarray(p)>=threshold
    positive=len(np.unique(np.asarray(patients)[y]));negative=len(np.unique(np.asarray(patients)[~y]))
    basis=np.stack([pred&y,pred&~y,~pred&y,~pred&~y],1).astype(float)
    clustered=np.zeros((len(ids),4));np.add.at(clustered,inv,basis)
    def ratios(v):
        tp,fp,fn,tn=v.T
        with np.errstate(divide='ignore',invalid='ignore'):return np.stack([tp/(tp+fn),tn/(tn+fp),tp/(tp+fp)],1)
    observed=ratios(basis.sum(0,keepdims=True))[0]
    result=dict(positive_patients=positive,negative_patients=negative,ci_eligible=positive>=30 and negative>=30)
    rng=np.random.default_rng(seed);draws=[]
    if result['ci_eligible']:
        for start in range(0,replicates,128):
            counts=np.array([np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids)) for _ in range(min(128,replicates-start))])
            draws.append(ratios(counts@clustered))
        draws=np.concatenate(draws)
    for j,name in enumerate(('sensitivity','specificity','precision')):
        result['HYP_'+name]=float(observed[j]) if np.isfinite(observed[j]) else None
        valid=draws[:,j][np.isfinite(draws[:,j])] if len(draws) else []
        ci=np.quantile(valid,[.025,.975]) if len(valid)>=.95*replicates else [None,None]
        result['HYP_'+name+'_low'],result['HYP_'+name+'_high']=ci
        result['HYP_'+name+'_valid_draws']=len(valid)
    return result
