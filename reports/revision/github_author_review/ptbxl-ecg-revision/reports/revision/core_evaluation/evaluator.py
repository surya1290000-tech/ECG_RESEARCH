"""Controlled worker APIs. Real-data operations require explicit authorization.

No module import opens a dataset, initializes CUDA or loads a checkpoint.
"""
from pathlib import Path
import json,os,sys,hashlib,csv,time
import numpy as np
from integrity import require,sha,guard,atomic,canonical
from protocol import definition,CLASSES,SEEDS,MODELS
from analysis import aligned,metric_vector,calibration,groups,subgroup_ci,aggregate_bootstrap,holm,reliability_figure
from signals import transform,preprocess,attention_summary,profile,overlay

def activate_code():
    """Real workers use only the authenticated inference-only source subset."""
    root=Path(__file__).parent/'frozen_code';anchor=Path(__file__).parent/'CODE_HASHES.json'
    require(root.is_dir() and anchor.is_file(),'authenticated frozen evaluation code missing')
    for n,h in json.loads(anchor.read_text()).items():require(sha(root/n)==h,'frozen source changed')
    for name,module in list(sys.modules.items()):
        if (name=='src' or name.startswith('src.') or name=='configs' or name.startswith('configs.')) and getattr(module,'__file__',None):
            require(Path(module.__file__).resolve().is_relative_to(root.resolve()),'foreign source module already imported; use fresh evaluation process')
    sys.path.insert(0,str(root))

def load_manifest(path,trusted):
    require(sha(path)==trusted,'frozen protocol SHA mismatch')
    m=json.loads(Path(path).read_text());require(m['protocol']==definition(),'prospective protocol changed')
    expected={(model,s,'selected') for model in MODELS for s in SEEDS}|{(model,s,'epoch5') for model in MODELS[:2] for s in SEEDS}
    require(len(m['checkpoints'])==30 and {(j['model'],j['seed'],j['kind']) for j in m['checkpoints']}==expected,'exact30 inventory')
    require(len({j['id'] for j in m['checkpoints']})==30,'duplicate checkpoint IDs')
    for j in m['checkpoints']:
        require(len(j['thresholds'])==5 and np.isfinite(j['thresholds']).all() and all(.05<=t<=.95 for t in j['thresholds']),'missing frozen thresholds; Fold9-only resolution requires separate approval')
    require(not m['blocked'],'frozen preparation unresolved blockers');return m

def prepare_test_data(dataset,out,auth,expected_metadata_sha):
    guard(auth,'fold10',dataset);require(not Path(out).exists(),'dataset output exists')
    activate_code()
    from src.data.multilabel_dataset import load_ptbxl_multilabel_metadata
    from src.phase2.dataset_compat import read_wfdb_signal
    require(sha(Path(dataset)/'ptbxl_database.csv')==expected_metadata_sha,'metadata anchor')
    df,_=load_ptbxl_multilabel_metadata(Path(dataset));test=df[df.strat_fold.eq(10)]
    require(len(test)==2158 and not set(test.patient_id)&set(df.loc[df.strat_fold.le(9),'patient_id']),'test cohort/patient isolation')
    from integrity import safe
    raw=[]
    for _,row in test.iterrows():
        p=Path(dataset)/safe(row.filename_lr)
        signal,meta=read_wfdb_signal(p)
        require(signal.shape==(1000,12) and np.isfinite(signal).all(),'test waveform dimensions/finite')
        require(float(meta['fs'])==100 and meta['sig_name']==['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'],'sampling/lead contract')
        require(all(u.lower()=='mv' for u in meta['units']),'physical mV units')
        raw.append(signal.T)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(out).with_suffix('.tmp')
    with tmp.open('xb') as f:np.savez(f,raw=np.asarray(raw,np.float32),ecg_ids=test.index.values,targets=np.stack(test.multihot_targets),patients=test.patient_id.values,age=test.age.values,sex=np.asarray(test.sex.fillna('unknown').astype(str).tolist(),dtype='U16'),fold=np.array(10),class_order=np.array(CLASSES),synthetic=np.array(False))
    os.replace(tmp,out)
    return dict(path=str(out),sha256=sha(out),fold=10,records=2158,training_executed=False)

def load_data(binding,auth,synthetic=False):
    if not synthetic:guard(auth,'fold10',binding['path'])
    require(sha(binding['path'])==binding['sha256'],'evaluation data hash')
    with np.load(binding['path'],allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    require(bool(d['synthetic']) is synthetic,'synthetic/real source mismatch')
    require(d['class_order'].tolist()==CLASSES and int(d['fold'])==10,'class order/partition')
    require(d['raw'].shape==(len(d['ecg_ids']),12,1000) and np.isfinite(d['raw']).all(),'raw array shape')
    require(d['targets'].shape==(len(d['ecg_ids']),5) and np.isin(d['targets'],[0,1]).all(),'labels')
    require(len(set(d['ecg_ids']))==len(d['ecg_ids']),'ECG uniqueness')
    require(all(len(d[k])==len(d['ecg_ids']) for k in ('patients','age','sex')),'metadata alignment')
    require(all(str(x) not in ('None','nan','') for x in d['patients']),'missing patient identity')
    return d

def load_model(job,evidence,device):
    import torch
    from src.phase2.model_variants import build_model
    from integrity import safe
    p=Path(evidence)/safe(job['checkpoint']);require(sha(p)==job['checkpoint_sha256'],'checkpoint hash')
    model=build_model(job['model']);state=torch.load(p,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True);return model.to(device).eval()

def infer_arrays(model,data,thresholds,condition=None,device='cpu',batch=128,attention=False):
    """Synthetic-testable real forward implementation; caller enforces auth."""
    import torch
    from src.phase2.dataset_compat import preprocess_ecg_signal
    predictions=[];weights=[];details=[]
    for start in range(0,len(data['raw']),batch):
        arrays=[]
        for raw,eid in zip(data['raw'][start:start+batch],data['ecg_ids'][start:start+batch]):
            changed,detail=transform(raw,condition,int(eid)) if condition else (raw,dict(domain='unperturbed'))
            x=preprocess(changed,preprocess_ecg_signal)
            detail['post_preprocess_delta_rms']=float(np.sqrt(np.mean((x-preprocess(raw,preprocess_ecg_signal))**2))) if condition else 0.
            detail['raw_delta_rms_mv']=float(np.sqrt(np.mean((changed-raw)**2)))
            arrays.append(x);details.append(dict(ecg_id=int(eid),**detail))
        with torch.inference_mode():
            x=torch.from_numpy(np.stack(arrays)).to(device)
            if attention:
                logits,w=model(x,return_attn=True);weights.extend(w.cpu().numpy())
            else:logits=model(x)
            predictions.extend(torch.sigmoid(logits).cpu().numpy())
    payload=dict(ecg_ids=data['ecg_ids'],targets=data['targets'],probs=np.asarray(predictions),thresholds=np.asarray(thresholds));aligned(payload)
    if attention:attention_summary(np.asarray(weights));payload['attention']=np.asarray(weights)
    return payload,details

def run_job(manifest,job_id,condition_id,binding,evidence,out,auth,device='cuda',synthetic=False,profile_repetition=None):
    if not synthetic:guard(auth,'inference',out)
    require(not Path(out).exists(),'duplicate execution: immutable attempt exists')
    job=next((j for j in manifest['checkpoints'] if j['id']==job_id),None);require(job is not None,'unregistered checkpoint')
    condition=next((c for c in manifest['protocol']['signals']['perturbations'] if c['id']==condition_id),None)
    require(condition_id=='clean' or condition is not None,'unregistered condition')
    require(condition is None or job['kind']=='selected','stress only selected core')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);result=dict(status='failed',job_id=job_id,condition=condition_id,synthetic_only=synthetic,checkpoint_sha256=job['checkpoint_sha256'],protocol_sha256=hashlib.sha256(canonical(manifest)).hexdigest(),training_executed=False)
    try:
        if not synthetic:activate_code()
        import torch
        torch.set_num_threads(2);torch.manual_seed(job['seed']);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        model=load_model(job,evidence,device)
        if profile_repetition is not None:
            if not synthetic:guard(auth,'profiling',out)
            require(job['kind']=='selected' and condition_id=='clean' and profile_repetition in (0,1,2),'profile job')
            atomic(out/'PROFILE.json',profile(model,device=device,process_repetition=profile_repetition))
        else:
            data=load_data(binding,auth,synthetic)
            payload,details=infer_arrays(model,data,job['thresholds'],condition,device,attention=job['model']=='ecg_resnet_attention' and condition is None)
            with (out/'predictions.npz').open('xb') as f:np.savez(f,**payload)
            atomic(out/'perturbation_details.json',details)
            result.update(records=len(data['ecg_ids']),prediction_sha256=sha(out/'predictions.npz'))
        result['status']='success'
    except BaseException as e:result['error']=repr(e);raise
    finally:
        result['files']={p.name:sha(p) for p in out.iterdir() if p.is_file()};atomic(out/'result.json',result)
    return result

def collect(manifest,results,data,output,reps=2000,auth=None):
    """Array-only; production caller must authenticate result manifests first."""
    if not bool(data['synthetic']):guard(auth or {},'fold10',results)
    out=Path(output);require(not out.exists(),'analysis overwrite');out.mkdir(parents=True)
    from analysis import patient_weights
    unique,inv,counts=patient_weights(data['patients'],reps)
    np.savez(out/'BOOTSTRAP_PATIENT_INVENTORY.npz',patients=unique,multiplicities=counts,seed=np.array(20241214))
    rows=[];classrows=[];cal=[];sub=[];hyp=[];paired={};ref=None
    from protocol import COVERAGE
    loaded={}
    def payload_path(job_id,condition):
        root=Path(results)/job_id
        if (root/'payload'/condition).is_dir():return root/'payload'/condition
        p=root/condition
        return p/'payload' if (p/'payload').is_dir() else p
    for j in manifest['checkpoints']:
        p=payload_path(j['id'],'clean');r=json.loads((p/'result.json').read_text())
        require(r['status']=='success' and r['checkpoint_sha256']==j['checkpoint_sha256'],'run identity/status')
        require(r['protocol_sha256']==hashlib.sha256(canonical(manifest)).hexdigest() and r['synthetic_only']==bool(data['synthetic']),'result protocol/synthetic binding')
        for n,h in r['files'].items():require(sha(p/n)==h,'prediction artifact changed')
        with np.load(p/'predictions.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
        ids,y,probs,t=aligned(a,ref)
        if ref is None:ref=a
        require(np.array_equal(ids,data['ecg_ids']) and np.array_equal(y,data['targets']),'metadata/target alignment')
        require(np.allclose(t,j['thresholds'],atol=0,rtol=0),'frozen threshold identity')
        loaded[j['model'],j['seed'],j['kind']]=a
        metrics=metric_vector(y,probs,t);rows.append(dict(id=j['id'],model=j['model'],seed=j['seed'],kind=j['kind'],macro_auroc=float(metrics[0]),macro_ap=float(metrics[1]),macro_f1=float(metrics[2])))
        from frozen_evaluation import class_metrics
        classrows.extend(dict(id=j['id'],**r) for r in class_metrics(y,probs,t))
        if j['kind']!='selected':continue
        cc=calibration(y,probs);cal.append(dict(id=j['id'],classes=cc));reliability_figure(cc,out/(j['id']+'_RELIABILITY.png'))
        for group,mask in groups(data,y).items():
            for c,name in enumerate(CLASSES):sub.append(dict(id=j['id'],group=group,diagnostic_class=name,**subgroup_ci(y[mask,c],probs[mask,c],t[c],data['patients'][mask],reps)))
        for group,mask in [('overall',np.ones(len(y),bool)),('isolated',(y[:,4]==1)&(y[:,:4].sum(1)==0))]:
            for label,threshold in [('frozen_F1',t[4])]+[(str(o['target_specificity']),o['threshold']) for o in j['hyp_operating_points']]:
                hyp.append(dict(id=j['id'],group=group,operating_point=label,threshold=float(threshold),**subgroup_ci(y[mask,4],probs[mask,4],threshold,data['patients'][mask],reps)))
        if 'attention' in a:
            summary=attention_summary(a['attention']);summary.update(ecg_ids=ids,targets=y)
            atomic(out/(j['id']+'_ATTENTION.json'),{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in summary.items()})
    for kind in ('selected','epoch5'):
        for control in MODELS:
            if control=='ecg_resnet_attention' or (kind=='epoch5' and control!='ecg_resnet_gap'):continue
            a={s:loaded['ecg_resnet_attention',s,kind] for s in SEEDS};b={s:loaded[control,s,kind] for s in SEEDS}
            paired[kind+':attention-minus-'+control]=aggregate_bootstrap(a,b,data['patients'],reps)
    for family,keys in [('primary',[(k,0) for k in paired if k.startswith('selected')]),('secondary',[(k,i) for k in paired if k.startswith('selected') for i in (1,2)]),('epoch5',[(k,i) for k in paired if k.startswith('epoch5') for i in range(3)])]:
        adjusted=holm([paired[k]['rows'][i]['seed_test']['p'] for k,i in keys])
        for (k,i),p in zip(keys,adjusted):paired[k]['rows'][i]['seed_test'].update(holm_p=p,family=family)
    with (out/'CORE_METRICS.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'CORE_CLASS_METRICS.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=classrows[0]);w.writeheader();w.writerows(classrows)
    summary=[]
    for kind in ('selected','epoch5'):
        for model in MODELS:
            rr=[r for r in rows if r['model']==model and r['kind']==kind]
            if not rr:continue
            require(len(rr)==5,'five-seed summary inventory')
            for metric in ('macro_auroc','macro_ap','macro_f1'):
                v=np.array([r[metric] for r in rr]);summary.append(dict(model=model,kind=kind,metric=metric,n=5,mean=float(v.mean()),sd=float(v.std(ddof=1)),median=float(np.median(v)),minimum=float(v.min()),maximum=float(v.max())))
    with (out/'CORE_MULTI_SEED_SUMMARY.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    for name,value in [('PAIRED_STATISTICS.json',paired),('CALIBRATION.json',cal),('SUBGROUP_RESULTS.json',sub),('HYP_RESULTS.json',hyp)]:atomic(out/name,value)
    # Stress predictions: shared clean reference, no threshold refit or repeated
    # clinical forward passes for statistical summaries.
    stress=[]
    for j in manifest['checkpoints']:
        if j['kind']!='selected':continue
        base=loaded[j['model'],j['seed'],'selected'];bv=metric_vector(base['targets'],base['probs'],base['thresholds'])
        for c in manifest['protocol']['signals']['perturbations']:
            p=payload_path(j['id'],c['id']);rr=json.loads((p/'result.json').read_text());require(rr['status']=='success','stress failure')
            require(rr['checkpoint_sha256']==j['checkpoint_sha256'],'stress checkpoint binding')
            require(rr['protocol_sha256']==hashlib.sha256(canonical(manifest)).hexdigest() and rr['synthetic_only']==bool(data['synthetic']),'stress protocol binding')
            for n,h in rr['files'].items():require(sha(p/n)==h,'stress artifact changed')
            with np.load(p/'predictions.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
            aligned(a,base);require(np.array_equal(a['thresholds'],base['thresholds']),'stress threshold changed')
            v=metric_vector(a['targets'],a['probs'],a['thresholds'])
            stress.append(dict(id=j['id'],condition=c['id'],macro_auroc=float(v[0]),macro_ap=float(v[1]),macro_f1=float(v[2]),delta_macro_auroc=float(v[0]-bv[0]),delta_macro_ap=float(v[1]-bv[1]),delta_macro_f1=float(v[2]-bv[2])))
    atomic(out/'ROBUSTNESS.json',stress)
    # Three realizations are averaged within model/seed/severity, never counted
    # as independent seeds or patients. Single-lead results remain per lead.
    from collections import defaultdict
    buckets=defaultdict(list);definitions={c['id']:c for c in manifest['protocol']['signals']['perturbations']}
    for row in stress:
        c=definitions[row['condition']];severity=str(c.get('leads',c.get('count',c.get('amplitude_mv',c.get('snr_db')))))
        buckets[row['id'],c['kind'],severity].append(row)
    summary=[]
    for (identity,kind,severity),rr in buckets.items():
        summary.append(dict(id=identity,kind=kind,severity=severity,realizations=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('macro_auroc','macro_ap','macro_f1','delta_macro_auroc','delta_macro_ap','delta_macro_f1')}))
    with (out/'ROBUSTNESS_SUMMARY.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    atomic(out/'ANALYSIS_MANIFEST.json',dict(training_executed=False,synthetic_only=bool(data['synthetic']),files={p.name:sha(p) for p in out.iterdir() if p.is_file()},reviewer_coverage=COVERAGE,limitations=['Patient CIs conditional on trained seeds','No convergence/equivalence claim','Clinical review pending; attention alignment descriptive']))
    return rows

def attention_examples(manifest,data,evidence,out,auth,synthetic=False,device='cpu'):
    """Ten representative Fold9 records only, all five selected Attention seeds."""
    if not synthetic:guard(auth,'inference',out)
    require(int(data['fold'])==9 and bool(data['synthetic']) is synthetic,'representatives must be Fold9')
    from signals import representatives
    selected=representatives(data['ecg_ids'],data['targets'],data['patients'])
    require(len(selected)==10,'ten distinct-patient examples required; report insufficient cohort rather than substitute')
    out=Path(out);out.mkdir(parents=True,exist_ok=False);atomic(out/'REPRESENTATIVE_SELECTION.json',selected)
    from src.phase2.dataset_compat import preprocess_ecg_signal
    for job in manifest['checkpoints']:
        if job['kind']!='selected' or job['model']!='ecg_resnet_attention':continue
        model=load_model(job,evidence,device)
        ix=[int(np.flatnonzero(data['ecg_ids']==r['ecg_id'])[0]) for r in selected]
        subset={k:v[ix] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(data['ecg_ids']) else v for k,v in data.items()}
        a,_=infer_arrays(model,subset,job['thresholds'],device=device,attention=True)
        normalized=np.stack([preprocess(x,preprocess_ecg_signal) for x in subset['raw']])
        np.savez(out/(job['id']+'_ATTENTION.npz'),**a,raw_mv=subset['raw'],normalized=normalized)
        for i,eid in enumerate(subset['ecg_ids']):overlay(subset['raw'][i],normalized[i],a['attention'][i],out/f'{job["id"]}_{eid}_ATTENTION_OVERLAY.png')
    atomic(out/'CLINICAL_REVIEW_REQUIRED.json',dict(status='pending',instruction='Clinician annotates original ECG landmarks blinded to model correctness/weights first; record reviewer and agreement. No clinical validity or causality claim from weights/entropy alone.'))

def external_feasibility(mapping):
    required=['source_version','license','sampling_hz','patient_identity','overlap_review','classes']
    require(all(k in mapping for k in required),'external compatibility fields missing')
    reasons=[]
    if not mapping['source_version'] or not mapping['license'] or not mapping['patient_identity']:reasons.append('source/license/patient identity missing')
    if not isinstance(mapping['sampling_hz'],(int,float)) or mapping['sampling_hz']<=0:reasons.append('sampling rate unresolved')
    for c in CLASSES:
        e=mapping['classes'].get(c,{})
        if not all(e.get(k) for k in ('positive_definition','negative_ascertainment','clinical_review')):reasons.append(c+': incompatible or unknown negative semantics')
    if not mapping['overlap_review'].get('independence_supported'):reasons.append('independence unresolved')
    return dict(status='blocked' if reasons else 'eligible_for_separate_acquisition_approval',reasons=reasons,external_authorized=False,downloaded=False,inference_executed=False,rule='Unknown labels masked, never negative; no unsupported five-class macro metric')

def run_unit(m,job_id,binding,evidence,out,auth,device='cuda',synthetic=False):
    if not synthetic:guard(auth,'fold10',out)
    job=next(j for j in m['checkpoints'] if j['id']==job_id)
    out=Path(out);out.mkdir(parents=True,exist_ok=False);result=dict(status='failed',protocol_sha256=hashlib.sha256(canonical(m)).hexdigest(),job_id=job_id,synthetic_only=synthetic)
    try:
        conditions=['clean']+([x['id'] for x in m['protocol']['signals']['perturbations']] if job['kind']=='selected' else [])
        for condition in conditions:run_job(m,job_id,condition,binding,evidence,out/condition,auth,device,synthetic)
        result['status']='success'
    finally:
        result['files']={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()};atomic(out/'result.json',result)
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--job',required=True);parser.add_argument('--condition',default='clean');parser.add_argument('--out',required=True);parser.add_argument('--profile-repetition',type=int)
    args=parser.parse_args();c=json.loads(Path(args.config).read_text());m=load_manifest(c['manifest'],c['manifest_sha256'])
    if args.condition=='all':
        run_unit(m,args.job,c['data'],c['evidence'],args.out,c['authorization'],c.get('device','cuda'))
    else:run_job(m,args.job,args.condition,c.get('data'),c['evidence'],args.out,c['authorization'],c.get('device','cuda'),profile_repetition=args.profile_repetition)
