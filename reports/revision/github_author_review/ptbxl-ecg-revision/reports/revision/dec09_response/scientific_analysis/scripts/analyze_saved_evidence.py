"""Dec 9 saved-Fold9-array analysis. No torch, checkpoints, raw caches or inference.

Run from any directory: python <this file>. Reuses the accepted frozen statistics.
This is descriptive analysis of checkpoint/threshold-selection validation data.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys, csv, json, hashlib, time, itertools
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parents[1]
TABLE=OUT/'tables'
CORE=ROOT/'reports/revision/core_evaluation'
FINAL=ROOT/'reports/revision/phase2_3/final_cpu'
sys.path[:0]=[str(CORE),str(ROOT/'reports/revision/phase2_3')]
from analysis import aligned, patient_weights, scores, metric_vector, interval, sign_flip, holm, calibration, groups, eligible, subgroup_ci
from join_fold9_metadata import load_fold9_metadata
from frozen_evaluation import wilson_interval

SEEDS=(42,123,2024,3407,7777)
CLASSES=('NORM','STTC','CD','MI','HYP')
NAMES={'ecg_resnet_gap':'GAP','ecg_resnet_attention':'Attention','xresnet1d':'XResNet1D','inceptiontime1d':'InceptionTime1D'}
GROUPS=('GAP','Attention','XResNet1D','InceptionTime1D','GMP','fixed-mV')
METRICS=('macro_auroc','macro_ap','macro_f1')
R=2000
BOOTSEED=20241214
CONSUMED={}
CHECKS=[]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def authentic(p,expected=None):
    p=Path(p); observed=sha(p)
    if expected is not None and observed!=expected:raise ValueError('SHA mismatch: '+str(p))
    CONSUMED[str(p.relative_to(ROOT)).replace('\\','/')]=observed
    return p

def readcsv(p):
    return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))

def writecsv(name,rows):
    rows=list(rows)
    if not rows:raise ValueError('empty output '+name)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (TABLE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:('' if v is None or isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()})

def check(name,condition):
    if not condition:raise AssertionError(name)
    CHECKS.append(name)

def load_data():
    frozen=json.loads(authentic(CORE/'FROZEN_CORE_EVALUATION.json','38f554da136cb9c19d57cea2a93ca1152e17a8984f236db2238ffbbcbbe13c6a').read_text())
    derived=json.loads(authentic(FINAL/'DERIVED_ABLATION_EVALUATION_INVENTORY.json','b4005a09c74f45f85bb6015aa126cb09fefee2dbd5335e3f31cadd02749260fc').read_text())
    audit=json.loads(authentic(ROOT/'reports/revision/phase2_2/closure/CORE_CLOSURE_AUDIT.json').read_text())
    markers={r['run_id']:r['completed_sha256'] for r in audit['runs']}
    data={};histories=[];resources=[];ref=None
    for entry in frozen['checkpoints']+derived['checkpoints']:
        ablation='condition' in entry
        if ablation:
            p=ROOT/entry['fold9_predictions'];mp=ROOT/entry['completion_marker'];hp=ROOT/entry['history']
            group='GMP' if entry['condition']=='GMP' else 'fixed-mV';kind='selected'
            thresholds=entry['frozen_thresholds']
        else:
            p=ROOT/'reports/revision/phase2_2/closure/evidence'/entry['fold9_predictions']
            mp=p.parent/'COMPLETED.json';hp=p.parent/'training_history.csv'
            group=NAMES[entry['model']];kind=entry['kind'];thresholds=entry['thresholds']
        authentic(p,entry['fold9_predictions_sha256'])
        with np.load(p,allow_pickle=False) as z:payload={k:np.array(z[k]) for k in z.files}
        payload['thresholds']=np.asarray(thresholds,float)
        ids,y,probs,t=aligned(payload,ref)
        if ref is None:ref=payload
        check(entry['id']+' thresholds finite and bound',np.isfinite(t).all() and t.shape==(5,))
        key=(group,kind,int(entry['seed']))
        check(entry['id']+' unique key',key not in data);data[key]=payload
        if kind!='selected':continue
        authentic(mp,entry['marker_sha256'] if ablation else markers[mp.parent.name])
        marker=json.loads(mp.read_text());authentic(hp,marker['history_csv_sha256'])
        if ablation:check(entry['id']+' history inventory match',sha(hp)==entry['history_sha256'])
        h=readcsv(hp);check(entry['id']+' 20 contiguous epochs',[int(float(r['epoch'])) for r in h]==list(range(1,21)))
        selected=int(marker['best_epoch'])
        check(entry['id']+' selected epoch',selected==entry['selected_epoch'])
        for row in h:histories.append(dict(configuration=group,seed=entry['seed'],selected_epoch=selected,**row))
        resources.append(dict(configuration=group,seed=entry['seed'],selected_epoch=selected,
            optimizer_steps=int(h[-1]['optimizer_steps_cumulative']),
            train_seconds=sum(float(r['train_time_sec']) for r in h),
            validation_seconds=sum(float(r['val_time_sec']) for r in h),
            epoch_wall_seconds=sum(float(r['epoch_time_sec']) for r in h),
            peak_allocated_gpu_mib=max(float(r['peak_gpu_mem_mb']) for r in h),
            peak_host_rss_mib=max(float(r['host_rss_mb']) for r in h),
            scope='training-loop measurements; excludes cooling/persistence; not inference latency'))
    check('40 exact selected/epoch5 payloads',len(data)==40)
    check('six selected configurations five seeds',all({s for g,k,s in data if g==group and k=='selected'}==set(SEEDS) for group in GROUPS))
    metadata=authentic(ROOT/'data/ptbxl/ptbxl_database.csv','7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b')
    join=load_fold9_metadata(metadata,ref['ecg_ids'])
    patients=np.array([join[int(e)]['patient_id'] for e in ref['ecg_ids']])
    meta={key:[join[int(e)][key] for e in ref['ecg_ids']] for key in ('age','sex')}
    check('2146 Fold9 ECGs and 1917 patients',len(patients)==2146 and len(set(patients))==1917)
    writecsv('ALL_SIX_TRAINING_HISTORIES.csv',histories)
    writecsv('SELECTED_EPOCHS_AND_RESOURCES.csv',resources)
    writecsv('AUTHENTICATED_FOLD9_METADATA_JOIN.csv',[dict(ecg_id=int(e),patient_id=int(patients[i]),age=meta['age'][i],sex=meta['sex'][i],strat_fold=9,**{c:int(ref['targets'][i,j]) for j,c in enumerate(CLASSES)}) for i,e in enumerate(ref['ecg_ids'])])
    summary=[]
    for group in GROUPS:
        rr=[r for r in resources if r['configuration']==group]
        summary.append(dict(configuration=group,n_seeds=5,selected_epochs=';'.join(str(r['selected_epoch']) for r in rr),epoch20_selections=sum(r['selected_epoch']==20 for r in rr),
            **{k+'_'+stat:float(getattr(np,stat)([r[k] for r in rr],**({'ddof':1} if stat=='std' else {}))) for k in ('train_seconds','validation_seconds','epoch_wall_seconds','peak_allocated_gpu_mib','peak_host_rss_mib') for stat in ('mean','std','min','max')}))
    writecsv('SIX_CONFIGURATION_RESOURCE_SUMMARY.csv',summary)
    return data,ref,patients,meta

def core_statistics(data,ref,patients):
    _,inv,counts=patient_weights(patients,R,BOOTSEED)
    check('accepted common patient draws',hashlib.sha256(counts.tobytes()).hexdigest()=='db92ddcb782f39f5b3623cc64b8f15a16588473fbff289ead4922ffae7d521a2')
    y=ref['targets'];draws={};observed={};runrows=[]
    for key,payload in data.items():
        g,k,s=key;point=metric_vector(y,payload['probs'],payload['thresholds']);observed[key]=point
        runrows.extend(dict(configuration=g,checkpoint=k,seed=s,metric=m,value=float(point[j]),partition='Fold9 selection-biased validation') for j,m in enumerate(METRICS))
        # Ablation/control intervals already accepted; compute new core/epoch5 draws once.
        if g in ('GMP','fixed-mV'):continue
        values=np.empty((R,3))
        for start in range(0,R,64):values[start:start+64]=scores(y,payload['probs'],counts[start:start+64,inv].astype(float),payload['thresholds'])
        draws[key]=values
        print('Bootstrap cached:',g,k,s,flush=True)
    writecsv('FOLD9_PER_SEED_METRICS.csv',runrows)
    summary=[]
    for g,k in dict.fromkeys((g,k) for g,k,s in data):
        a=np.array([observed[g,k,s] for s in SEEDS])
        for j,m in enumerate(METRICS):summary.append(dict(configuration=g,checkpoint=k,metric=m,n_seeds=5,mean=float(a[:,j].mean()),sd=float(a[:,j].std(ddof=1)),median=float(np.median(a[:,j])),min=float(a[:,j].min()),max=float(a[:,j].max()),partition='Fold9 selection-biased validation'))
    writecsv('FOLD9_SIX_CONFIGURATION_AND_EXACT5_SUMMARY.csv',summary)
    contrasts=[]
    for a,b in itertools.combinations(('GAP','Attention','XResNet1D','InceptionTime1D'),2):
        # Attention minus GAP is the principal sign convention.
        if (a,b)==('GAP','Attention'):a,b=b,a
        contrasts.append((a,'selected',b,'selected','core_selected'))
    contrasts.append(('Attention','epoch5','GAP','epoch5','exact_epoch5'))
    # Discover exact spelling from bound manifest, never substitute a selected checkpoint.
    epochkind=next(k for g,k,s in data if k!='selected')
    contrasts=[(a,epochkind if ka=='epoch5' else ka,b,epochkind if kb=='epoch5' else kb,f) for a,ka,b,kb,f in contrasts]
    for g in ('GAP','Attention'):contrasts.append((g,'selected',g,epochkind,'budget_within_model'))
    paired=[]
    for a,ka,b,kb,family in contrasts:
        diffs=np.array([observed[a,ka,s]-observed[b,kb,s] for s in SEEDS])
        boot=np.mean([draws[a,ka,s]-draws[b,kb,s] for s in SEEDS],axis=0)
        for j,m in enumerate(METRICS):
            ci=interval(boot[:,j],float(diffs[:,j].mean()));wide=interval(boot[:,j],float(diffs[:,j].mean()),1-.05/3)
            sf=sign_flip(diffs[:,j])
            paired.append(dict(configuration_a=a,checkpoint_a=ka,configuration_b=b,checkpoint_b=kb,metric=m,family=family,sign='A_minus_B',seed_sd=sf['sd'],exact_sign_flip_p=sf['p'],patterns=32,**ci,familywise_ci_low=wide['ci_low'],familywise_ci_high=wide['ci_high'],source='new aggregate using actual frozen thresholds',interpretation='descriptive selection-biased Fold9; seeds fixed; no equivalence/superiority claim'))
    # Reuse nine existing five-seed ablation paired estimates, rather than recomputing them.
    for file in ('FOLD9_PAIRED_FIVE_SEED_CLUSTERED_CI.csv','FOLD9_GMP_VS_ATTENTION_CLUSTERED_CI.csv'):
        for row in readcsv(authentic(FINAL/file)):
            paired.append(dict(configuration_a={'fixed_mV':'fixed-mV'}.get(row['variant'],row['variant']),checkpoint_a='selected',configuration_b={'GAP_control':'GAP','Attention_control':'Attention'}.get(row['control'],row['control']),checkpoint_b='selected',metric=row['metric'],family='ablation_descriptive',sign='A_minus_B',**{k:row[k] for k in ('seed_sd','exact_sign_flip_p','observed','requested','valid','confidence','ci_low','ci_high')},source='reused accepted '+file,interpretation='descriptive selection-biased Fold9; frozen confirmatory family unchanged'))
    # The already frozen confirmatory family is kept separate; these p-values are descriptive.
    for family in ('core_selected','exact_epoch5','budget_within_model'):
        rr=[r for r in paired if r['family']==family]
        for r,p in zip(rr,holm([r['exact_sign_flip_p'] for r in rr])):r['descriptive_family_holm_p']=p
    writecsv('FIVE_SEED_PAIRED_PATIENT_BOOTSTRAP.csv',paired)
    np.savez_compressed(OUT/'FOLD9_CORE_AND_EXACT5_BOOTSTRAP_DRAWS.npz',**{'__'.join(map(str,k)):v for k,v in draws.items()})
    return summary,paired

def subgroup_analysis(data,ref,patients,meta):
    y=ref['targets']; masks=groups(meta,y)
    for age in ('<45','45-64','65-79','>=80','suppressed','unknown'):masks.setdefault('age:'+age,np.zeros(len(y),bool))
    for sex in ('0','1','unknown'):masks.setdefault('sex:'+sex,np.zeros(len(y),bool))
    masks={'all_Fold9':np.ones(len(y),bool),**masks}
    rows=[];agg=[];eligibility=[];isolated=[]
    for name,mask in masks.items():
        yy=y[mask];patient=patients[mask];n=len(yy);up,inv=np.unique(patient,return_inverse=True)
        if len(up)>1:_,_,counts=patient_weights(patient,R,BOOTSEED)
        else:counts=None
        for c,cls in enumerate(CLASSES):
            binary=yy[:,c];e=eligible(binary,patient)
            eligibility.append(dict(subgroup=name,diagnostic_class=cls,records=n,positive_records=int(binary.sum()),negative_records=int(n-binary.sum()),**e,
                discrimination_rule='AUROC/AP/F1 CI: >=50 patients, >=20 positive patients, >=20 negative patients; no sparse-group ranking',
                ratio_rule='sensitivity/specificity/precision CI: >1 patient cluster, denominator >0, >=95% valid bootstrap draws',
                diagnostic_combination_caveat='Exact-label subgroups are target-constant; no discrimination ranking; positive-only precision is not clinical PPV'))
            for g in GROUPS:
                points=[];seed_draws=[]
                for seed in SEEDS:
                    payload=data[g,'selected',seed];p=payload['probs'][mask,c];t=payload['thresholds'][c];pred=p>=t
                    basis=np.stack([pred&(binary==1),pred&(binary==0),~pred&(binary==1),~pred&(binary==0)],1).astype(float)
                    totals=basis.sum(0);tp,fp,fn,tn=totals
                    ratio=lambda num,den:float(num/den) if den else np.nan
                    point=np.array([roc_auc_score(binary,p) if len(np.unique(binary))==2 else np.nan,
                        average_precision_score(binary,p) if binary.sum()>0 else np.nan,
                        ratio(2*tp,2*tp+fp+fn),ratio(tp,tp+fn),ratio(tn,tn+fp),ratio(tp,tp+fp)])
                    draw=np.full((R,6),np.nan)
                    if counts is not None:
                        cluster=np.zeros((len(up),4));np.add.at(cluster,inv,basis)
                        tpv,fpv,fnv,tnv=(counts@cluster).T
                        with np.errstate(divide='ignore',invalid='ignore'):
                            draw[:,3:]=np.stack([tpv/(tpv+fnv),tnv/(tnv+fpv),tpv/(tpv+fpv)],1)
                        if e['eligible']:
                            for start in range(0,R,64):draw[start:start+64,:3]=scores(binary[:,None],p[:,None],counts[start:start+64,inv].astype(float),[t])
                    points.append(point);seed_draws.append(draw)
                    for j,metric in enumerate(('auroc','average_precision','f1','sensitivity','specificity','precision')):
                        ci=interval(draw[:,j],point[j]);denoms={3:(tp,tp+fn),4:(tn,tn+fp),5:(tp,tp+fp)}
                        wlo,whi=wilson_interval(*denoms[j]) if j in denoms and denoms[j][1]>0 else (None,None)
                        row=dict(configuration=g,seed=seed,subgroup=name,diagnostic_class=cls,metric=metric,records=n,patients=len(up),positive_records=int(binary.sum()),negative_records=n-int(binary.sum()),positive_patients=e['positive_patients'],negative_patients=e['negative_patients'],discrimination_eligible=e['eligible'],tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),threshold=float(t),**ci,record_wilson_low=wlo,record_wilson_high=whi,
                            caveat='records Wilson ignores patient dependence; no CI/ranking for ineligible discrimination; Fold9 selection-biased')
                        rows.append(row)
                        if name=='isolated_HYP' and cls=='HYP':isolated.append(row)
                points=np.array(points);seed_draws=np.array(seed_draws)
                # A draw must be valid for all five seeds; no nanmean-based seed dropping.
                aggregate=np.mean(seed_draws,axis=0)
                for j,metric in enumerate(('auroc','average_precision','f1','sensitivity','specificity','precision')):
                    point=float(points[:,j].mean());ci=interval(aggregate[:,j],point)
                    agg.append(dict(configuration=g,subgroup=name,diagnostic_class=cls,metric=metric,n_seeds=5,records=n,patients=len(up),positive_records=int(binary.sum()),negative_records=n-int(binary.sum()),positive_patients=e['positive_patients'],negative_patients=e['negative_patients'],discrimination_eligible=e['eligible'],seed_sd=float(points[:,j].std(ddof=1)),**ci,
                        interpretation='mean of per-seed metrics; common patient resamples; no probability ensembling; fixed trained seeds; validation only'))
        print('Subgroups:',name,n,'records',len(up),'patients',flush=True)
    writecsv('SUBGROUP_ELIGIBILITY_AND_COUNTS.csv',eligibility)
    writecsv('SUBGROUP_PER_SEED_ALL_CLASSES.csv',rows)
    writecsv('SUBGROUP_FIVE_SEED_ALL_CLASSES.csv',agg)
    writecsv('ISOLATED_HYP_PER_SEED_WILSON_AND_CLUSTER_CI.csv',isolated)
    writecsv('OVERALL_AND_ISOLATED_HYP_FIVE_SEED.csv',[r for r in agg if r['diagnostic_class']=='HYP' and r['subgroup'] in ('all_Fold9','isolated_HYP')])
    historical=[]
    for g,tp in [('GAP',1),('Attention',8),('InceptionTime1D',4)]:
        lo,hi=wilson_interval(tp,56);historical.append(dict(configuration=g,tp=tp,positive_records=56,sensitivity=tp/56,record_wilson_low=lo,record_wilson_high=hi,
            source='historical submitted manuscript counts only; no new test access',patients='unavailable',patient_cluster_ci='blocked: historical subgroup patient IDs/predictions not accessed',
            cohort='historical isolated-HYP definition excludes STTC/CD/MI; not the current strict five-label Fold9 definition'))
    writecsv('HISTORICAL_ISOLATED_HYP_DERIVED_WILSON.csv',historical)
    prior=readcsv(authentic(FINAL/'PRIOR_SUBGROUP_ELIGIBILITY_RECONCILIATION.csv'))
    writecsv('PRIOR_HYP_ONLY_RECONCILIATION_PRESERVED.csv',prior)
    return agg

def calibration_analysis(data,ref):
    rr=readcsv(authentic(FINAL/'FOLD9_CALIBRATION.csv'));bins=readcsv(authentic(FINAL/'FOLD9_RELIABILITY_BINS.csv'))
    remap={'GAP_control':'GAP','Attention_control':'Attention','fixed_mV':'fixed-mV'}
    for row in rr+bins:row['configuration']=remap.get(row.pop('group'),row.get('group')) if False else remap.get(row['group'],row['group']);row.pop('group',None)
    for g in ('XResNet1D','InceptionTime1D'):
        for seed in SEEDS:
            for row in calibration(ref['targets'],data[g,'selected',seed]['probs']):
                rr.append(dict(configuration=g,seed=seed,diagnostic_class=row['diagnostic_class'],brier=row['brier'],ece=row['ece'],bins=10))
                for b in row['bins']:bins.append(dict(configuration=g,seed=seed,diagnostic_class=row['diagnostic_class'],**b))
    check('150 classwise calibration rows',len(rr)==150)
    writecsv('SIX_CONFIGURATION_CALIBRATION.csv',rr);writecsv('SIX_CONFIGURATION_RELIABILITY_BINS.csv',bins)
    summary=[]
    for g in GROUPS:
        for c in CLASSES:
            found=[r for r in rr if r['configuration']==g and r['diagnostic_class']==c];check('calibration five seeds '+g+c,len(found)==5)
            for m in ('brier','ece'):
                v=np.array([float(r[m]) for r in found]);summary.append(dict(configuration=g,diagnostic_class=c,metric=m,mean=float(v.mean()),sd=float(v.std(ddof=1)),n_seeds=5,bins=10))
    writecsv('SIX_CONFIGURATION_CALIBRATION_SUMMARY.csv',summary)

def regression_tests():
    # Actual accepted functions and the actual aggregation helpers used above.
    rng=np.random.default_rng(123);y=rng.integers(0,2,(60,5));p=np.round(rng.random((60,5)),1);t=np.array([.1,.2,.4,.7,.9])
    got=scores(y,p,np.ones((1,60)),t)[0]
    expected=[roc_auc_score(y,p,average='macro'),average_precision_score(y,p,average='macro'),f1_score(y,p>=t,average='macro')]
    check('vectorized tie-aware metrics match sklearn',np.allclose(got,expected,atol=1e-12))
    check('F1 uses individual frozen thresholds',abs(got[2]-f1_score(y,p>=.5,average='macro'))>1e-4)
    patients=np.repeat(np.arange(30),2)
    check('patient draws deterministic',np.array_equal(patient_weights(patients,20)[2],patient_weights(patients,20)[2]))
    check('undefined CI not fabricated',interval(np.full(20,np.nan),np.nan)['ci_low'] is None)
    check('five-seed minimum exact p',sign_flip(np.ones(5))['p']==.0625)
    payload=dict(ecg_ids=np.arange(60),targets=y,probs=p,thresholds=t)
    wrong=dict(payload,ecg_ids=np.arange(60)[::-1])
    try:aligned(wrong,payload)
    except Exception:check('misaligned ECG order rejected',True)
    else:raise AssertionError('alignment')
    try:aligned(dict(payload,thresholds=[np.nan]*5))
    except Exception:check('invalid threshold rejected',True)
    else:raise AssertionError('threshold')
    test=subgroup_ci(np.ones(60,int),p[:,0],.5,patients,reps=30)
    check('positive-only specificity undefined',test['metrics']['specificity']['observed'] is None)
    check('constant-class discrimination ineligible',not test['eligible'] and 'auroc' not in test['metrics'])
    lo,hi=wilson_interval(8,56);check('Wilson count regression',lo<8/56<hi and .07<lo<.08)

def main():
    started=time.perf_counter();TABLE.mkdir(exist_ok=True,parents=True)
    regression_tests();data,ref,patients,meta=load_data()
    summary,paired=core_statistics(data,ref,patients)
    sub=subgroup_analysis(data,ref,patients,meta);calibration_analysis(data,ref)
    check('30 runs 600 epochs',len(readcsv(TABLE/'ALL_SIX_TRAINING_HISTORIES.csv'))==600)
    check('640800 optimizer steps',sum(int(r['optimizer_steps']) for r in readcsv(TABLE/'SELECTED_EPOCHS_AND_RESOURCES.csv'))==640800)
    check('no torch imported','torch' not in sys.modules)
    result=dict(status='PASS saved-array descriptive validation',partition='Fold9 checkpoint/threshold-selection validation; selection-biased',
        records=2146,patients=1917,configurations=6,selected_runs=30,exact_epoch5_entries=10,bootstrap_replicates=R,bootstrap_seed=BOOTSEED,
        bootstrap_aggregation='same patient multiplicities for all models/seeds; mean of five per-seed metrics, not probabilities; fixed trained seeds',
        CIs='nominal percentile 95%; wide three-endpoint intervals recorded separately; no new confirmatory claim',
        subgroup_rules='Frozen metric-specific ratio rules; 50/20/20 patients for discrimination CIs, extended conservatively to F1; >=95% valid draws; Wilson is record-level only',
        historical_counts='Historical 56-record test subgroup handled from published counts only, independently of new strict isolated-HYP Fold9 cohort',
        waveform_reads=0,cache_reads=0,checkpoint_weight_reads=0,model_inference=False,training=False,cuda=False,fold10_access=False,
        checks=CHECKS,check_count=len(CHECKS),consumed_sha256=CONSUMED,script_sha256=sha(__file__),elapsed_seconds=time.perf_counter()-started,
        exact_blockers=['Training AUROC/AP/F1 not saved; only train loss and validation metrics can be plotted.',
            'Historical isolated-HYP patient-cluster CI needs unaccessed historical patient-level outputs.',
            'No new final-test predictions, attention tensors/waveforms, masking/robustness predictions or synchronized inference profiles are present.'])
    (OUT/'SAVED_ARRAY_ANALYSIS_VALIDATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','check_count','elapsed_seconds','waveform_reads','model_inference')},indent=2),flush=True)

if __name__=='__main__':main()
