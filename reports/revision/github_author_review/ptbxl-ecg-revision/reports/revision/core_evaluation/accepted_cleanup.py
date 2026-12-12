"""Non-frozen Stage B wrapper. Importing this module never trains or reads waveforms."""
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import stat
import subprocess
import sys
import time
import threading
import uuid
import zipfile

ARCHIVE = '5836f5e6b2b681cc5b87d94b856cd7ac96bda640ec9ab8f51ac8c5b7d894e154'
EVIDENCE = 'a81f817cf11766d5f244bd2c677bcef4854a83405c623cf2867c89c76b56464d'
THERMAL = '710aef8c1c16f8a9b3efda5c64962ac941be48ff5ba9485d2da4a259b6fe1037'
RAW_TREE = '61048399f2d6acfc05783533522c0a0bd2d9065a01f5ac0c11499fd31dbdc262'
DEPLOY = '5aa0a2aecf0c370646449d1527ae5cac892ec8a6f22912eeb34b55505f2fd2ec'
CACHES = {'split_cache_n17084_2d861dc4feae.npz':'ce606e9b64a44914584f5576ffbe7742bdb109371277612b62bcb656dbc515d6', 'split_cache_n2146_fa2308fb7558.npz':'a6a2704988de2e6ec105be719cde3b22908728389429b80e038ae86d947533c3'}
MODELS = dict(zip(['arm_a_gap','arm_a_attn','arm_a_xresnet','arm_a_inception','arm_b_p1_gap','arm_b_p1_attn','arm_b_p2_xresnet','arm_b_p2_inception'], ['ecg_resnet_gap','ecg_resnet_attention','xresnet1d','inceptiontime1d']*2))
RETAINED = list(MODELS)[:3]
WAVES = {'W1':[('arm_a_inception',0)], 'W2':[('arm_b_p1_gap',0),('arm_b_p1_attn',1)], 'W3':[('arm_b_p2_xresnet',0),('arm_b_p2_inception',1)]}
FIXED = dict(seed=42,epochs=2,batch_size=16,lr=.001,weight_decay=.0001,scheduler='none',loss_mode='bce',norm_mode='per_record_zscore',synthetic_only=False,is_pilot_only=True,promote_to_final_results=False,status='completed')
SEGMENT = dict(segmented_execution=True,controlled_scaling_comparison_valid=False,empirical_overall_measured_speedup=None,core_compute_budget_projection=None)
HISTORICAL_INVENTORY = '53e6861c3dcb1e48880341e51f53c7d4f2d98e58be24aaa433d4da4c41aae8e3'
THERMAL_POLICY = dict(active_readiness_c=65.0, proposed_cloud_idle_readiness_c=70.0, emergency_stop_c=82.0, consecutive_samples=5, pending_human_approval=True)
READINESS_TIMEOUT_SEC = 180.0
DEC06 = '0e7cfedeb5bb9a0df5c9fe02b9870b1fc370390b5cbe5294688ade346025183f'
W1_EXTERNAL = 'f247d9efba79ffe3b7ecfa71be4e137db67ebb5f18ca6f12a8d2f3d30b6bef9c'

def restore_dec06(work, archive, trusted_hash):
    work=Path(work)
    require(trusted_hash==DEC06,'independently registered Dec06 hash required')
    dest=work/('dec06_'+uuid.uuid4().hex)
    authenticated_extract(archive,trusted_hash,dest)
    hashes=read(dest/'CHECKSUMS.json')
    require(set(hashes)=={p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file() and p.name!='CHECKSUMS.json'},'Dec06 inventory mismatch')
    for n,h in hashes.items(): safe(n);require(sha(dest/n)==h,'Dec06 member corruption')
    require(read(dest/'binding.json')==read(work/'binding.json')==scientific_binding(),'Dec06 scientific binding mismatch')
    _predecessor_gate(work,'W2')
    require(read(work/'external_receipt.json').get('W1')==W1_EXTERNAL,'authenticated W1 restoration required')
    mapping={'W2_interruption/result.json':'payload/waves/W2/result.json','W2_interruption/telemetry.jsonl':'payload/waves/W2/telemetry.jsonl','W2_terminal.json':'W2_terminal.json'}
    for src,dst in mapping.items():
        p=work/dst
        require(not p.exists() or sha(p)==hashes[src],'Dec06 restore collision')
    for src,dst in mapping.items():
        p=work/dst;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists(): shutil.copy2(dest/src,p)
    atomic(work/'dec06_restoration.json',{'archive_sha256':trusted_hash,'files':{dst:hashes[src] for src,dst in mapping.items()}})
    history=work/'payload/history/dec06'
    if not history.exists(): shutil.copytree(dest,history)
    else:
        for n,h in hashes.items(): require(sha(history/safe(n))==h,'Dec06 historical copy changed')
    return {'status':'restored_original_bytes','archive_sha256':trusted_hash}

def process_absence(w):
    import psutil
    for proc in psutil.process_iter():
        try:
            cmd=proc.cmdline();env=proc.environ()
            require(cmd is not None and env is not None,'inaccessible process information')
            require(not env.get('STAGE_B_WORKER_TOKEN') and not any(rid in ' '.join(cmd) for rid,_ in WAVES[w]),'active worker process found')
        except (psutil.NoSuchProcess,psutil.ZombieProcess): continue
        except psutil.AccessDenied as e: raise ValueError('worker absence scan incomplete: inaccessible PID '+str(proc.pid)) from e

def claim_attempt(work,w):
    work=Path(work);wd=work/'payload/waves'/w
    if wd.exists():
        require({p.name for p in wd.iterdir()}=={'recovery_authorization.json'},'duplicate or unaudited attempt blocked')
        a=read(wd/'recovery_authorization.json')
        require(a.get('approved') is True and a.get('wave')==w and a.get('binding')==scientific_binding() and a.get('module_sha256')==sha(__file__) and a.get('workspace')==str(work.resolve()) and time.time()<a.get('expires',0),'stale recovery authorization')
        ar=work/safe(a['archive']);m=read(ar/'IMMUTABLE_ATTEMPT_MANIFEST.json')
        require(sha(ar/'IMMUTABLE_ATTEMPT_MANIFEST.json')==a['manifest_sha256'],'attempt manifest changed')
        for n,h in m['files'].items(): require(sha(ar/safe(n))==h,'archived evidence changed')
        process_absence(w)
    else: wd.mkdir(parents=True,exist_ok=False)
    # Exclusive creation is the irreversible, single-use claim. A crash leaves it
    # in place and requires a new audit; no recovery ticket is silently reused.
    with (wd/'dispatch_claim.json').open('x',encoding='utf8') as f:
        json.dump({'wave':w,'module_sha256':sha(__file__),'time':time.time()},f);f.flush();os.fsync(f.fileno())
    return wd

def progress(message):
    print('[Stage B] '+str(message), flush=True)

def _attempt_files(root):
    root=Path(root); return sorted(p for p in root.rglob('*') if p.is_file()) if root.exists() else []

def export_attempt_evidence(work, w, label='failure_audit'):
    """Export only an interrupted/failed attempt and its immutable history."""
    work=Path(work); wd=work/'payload/waves'/w; terminal=work/(w+'_terminal.json')
    require(w in WAVES and wd.exists() and (wd/'result.json').exists(),'failed attempt evidence is missing')
    sources=[]
    for p in _attempt_files(wd): sources.append((p,Path('attempt')/w/p.relative_to(wd)))
    if terminal.exists(): sources.append((terminal,Path('attempt')/w/terminal.name))
    history=work/'payload/wave_attempt_history'/w
    if history.exists():
        for p in _attempt_files(history): sources.append((p,Path('history')/w/p.relative_to(history)))
    require(sources,'empty attempt evidence')
    out=work/'exports'/(label+'_'+w+'_'+uuid.uuid4().hex); tmp=out.with_suffix('.tmp')
    manifest={n.as_posix():sha(p) for p,n in sources}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p,n in sources: z.write(p,n.as_posix())
        z.writestr('BUNDLE_MANIFEST.json',json.dumps(manifest,sort_keys=True))
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),'failure export verification')
    zp=out.with_suffix('.zip'); os.replace(tmp,zp); bp=out.with_suffix('.bin'); shutil.copy2(zp,bp); digest=sha(zp); require(sha(bp)==digest,'failure transport mismatch')
    zp.with_suffix('.zip.sha256').write_text(digest+'  '+zp.name+'\n')
    return {'zip':str(zp),'bin':str(bp),'sha256':digest,'attempt_manifest':manifest}

def _predecessor_gate(work,w):
    previous={'W1':None,'W2':'W1','W3':'W2'}[w]
    if previous:
        require(previous in read(work/'external_receipt.json'),'authenticated predecessor persistence missing')
        require(read(work/'payload/waves'/previous/'result.json')['status']=='success','predecessor failed')
        for rid,gpu in WAVES[previous]: verify_run(work/'payload/runs'/rid,rid,validation_reference(work))
    verify_retained(work)

def attest_interrupted_attempt(work,w):
    """Audit a legacy pre-dispatch failure produced before explicit absence fields."""
    import psutil
    work=Path(work); require(w in WAVES,'unknown wave'); _predecessor_gate(work,w)
    wd=work/'payload/waves'/w; require(wd.exists() and (wd/'result.json').exists(),'no failed wave attempt to attest')
    result=read(wd/'result.json'); require(result.get('status')=='failed','only failed attempts can be attested')
    require(result.get('cleanup_verified') is True and result.get('execution_wall_seconds') is None,'attempt indicates training or unverified cleanup')
    require(result.get('worker_identities')==[],'registered worker identities present')
    require(not any((work/'payload/runs'/rid).exists() for rid,_ in WAVES[w]),'training run artifact exists')
    require(read(work/'binding.json')==scientific_binding(),'scientific binding mismatch')
    allowed={'result.json','telemetry.jsonl','dispatch_claim.json','recovery_authorization.json','prelaunch_recovery_attestation.json'}
    require(all(p.is_file() and p.name in allowed for p in wd.iterdir()),'unexpected training artifact')
    require(result.get('worker_launch_count',0)==0 and result.get('dispatch_started',False) is False,'worker launch evidence exists')
    if 'dispatch_started' not in result:
        receipt=read(work/'dec06_restoration.json')
        require(w=='W2' and receipt['archive_sha256']==DEC06,'legacy source authentication missing')
        for n,h in receipt['files'].items(): require(sha(work/safe(n))==h,'legacy evidence changed')
    process_absence(w)
    attestation={'status':'passed','wave':w,'module_sha256':sha(__file__),'binding':scientific_binding(),'worker_identities':[],'active_matches':[],'process_scan_complete':True,'training_artifacts_absent':True,'result_sha256':sha(wd/'result.json'),'time':time.time()}
    atomic(wd/'prelaunch_recovery_attestation.json',attestation)
    progress(f'{w}: legacy pre-launch interruption independently attested; no worker process or run artifact found')
    return attestation

def recover_interrupted_attempt(work,w,approved=False):
    """Archive a pre-dispatch failure and authorize one explicit fresh attempt."""
    require(approved is True,'explicit human recovery authorization required')
    work=Path(work); require(w in WAVES,'unknown wave'); _predecessor_gate(work,w)
    wd=work/'payload/waves'/w; terminal=work/(w+'_terminal.json')
    require(wd.exists() and (wd/'result.json').exists(),'no failed wave attempt to recover')
    result=read(wd/'result.json'); require(result.get('status')=='failed','only failed attempts can be recovered')
    require(result.get('cleanup_verified') is True,'cleanup verification missing')
    attestation=attest_interrupted_attempt(work,w)
    require(result.get('worker_launch_count',0)==0 and result.get('dispatch_started',False) is False,'worker launch evidence exists')
    require(result.get('execution_wall_seconds') is None,'execution time indicates training started')
    require(not any((work/'payload/runs'/rid).exists() for rid,_ in WAVES[w]),'training run artifact exists')
    names={p.name for p in _attempt_files(wd)}
    require(names <= {'result.json','telemetry.jsonl','dispatch_claim.json','recovery_authorization.json','prelaunch_recovery_attestation.json'},'unexpected training artifact in failed attempt')
    require(read(work/'binding.json')==scientific_binding(),'scientific binding mismatch')
    archive=work/'payload/wave_attempt_history'/w/((time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()))+'_'+uuid.uuid4().hex)
    archive.mkdir(parents=True,exist_ok=False); os.rename(wd,archive/'wave')
    if terminal.exists(): shutil.move(str(terminal),str(archive/'terminal.json'))
    inventory={p.relative_to(archive).as_posix():sha(p) for p in _attempt_files(archive)}
    atomic(archive/'IMMUTABLE_ATTEMPT_MANIFEST.json',{'wave':w,'source_status':'failed','files':inventory,'recovery_authorized':True,'automatic_retry':False})
    for p in _attempt_files(archive):
        try: os.chmod(p,stat.S_IREAD)
        except OSError: pass
    wd.mkdir(parents=True)
    atomic(wd/'recovery_authorization.json',{'wave':w,'approved':True,'archive':archive.relative_to(work).as_posix(),'automatic_retry':False,'binding':scientific_binding(),'module_sha256':sha(__file__),'workspace':str(work.resolve()),'expires':time.time()+1800,'manifest_sha256':sha(archive/'IMMUTABLE_ATTEMPT_MANIFEST.json')})
    progress(f'{w} failed attempt archived; explicit recovered-attempt authorization recorded')
    return {'status':'archived_for_explicit_retry','wave':w,'archive':str(archive),'automatic_retry':False}

def scientific_binding():
    return {'archive_sha256':ARCHIVE,'integrity_evidence_sha256':EVIDENCE,'thermal_sha256':THERMAL,'deployment_archive_sha256':DEPLOY,'cache_sha256':dict(CACHES),**SEGMENT}

def validation_reference(work):
    import numpy as np
    name='split_cache_n2146_fa2308fb7558.npz'
    p=Path(work)/'cache'/name
    require(sha(p)==CACHES[name],'validation cache authentication failed')
    with np.load(p,allow_pickle=False) as z:
        return z['ecg_ids'].copy(),z['Y'].copy()

def verify_retained(work, root=None):
    root=Path(root) if root is not None else Path(work)/'payload'
    inventory=read(root/'history/retained_inventory.json')
    digest=hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(digest==HISTORICAL_INVENTORY,'original thermal inventory changed')
    actual={p.relative_to(root/'runs').as_posix() for rid in RETAINED for p in (root/'runs'/rid).rglob('*') if p.is_file()}
    require(actual==set(inventory),'retained inventory membership changed')
    for n,h in inventory.items():
        safe(n)
        require(sha(root/'runs'/n)==h,'retained original artifact changed: '+n)
        require(sha(root/'history/thermal/arm_a_single'/n)==h,'historical snapshot changed: '+n)
    reference=validation_reference(work)
    for rid in RETAINED: verify_run(root/'runs'/rid,rid,reference)

def require(ok, why):
    if not ok: raise ValueError(why)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def atomic(p, obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name('.tmp_'+p.name+'_'+uuid.uuid4().hex)
    with tmp.open('w',encoding='utf8') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def read(p): return json.loads(Path(p).read_text(encoding='utf8'))

def safe(name):
    p=PurePosixPath(name)
    require(bool(name) and not p.is_absolute() and '\\' not in name and ':' not in name and '..' not in p.parts, 'unsafe path '+name)
    return p

def authenticated_extract(archive, expected, dest):
    require(len(expected)==64 and sha(archive)==expected,'external archive hash mismatch')
    dest=Path(dest); require(not dest.exists(),'extraction target already exists')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist(); require(len(names)==len(set(names)),'duplicate ZIP members')
        for i in z.infolist():
            safe(i.filename); require(not stat.S_ISLNK(i.external_attr>>16),'symlink in ZIP')
        require(z.testzip() is None,'ZIP CRC failure')
        dest.mkdir(parents=True)
        z.extractall(dest)
    return dest

def _semantic_json_equal(left, right):
    """Permit only representation differences for authenticated JSON payloads."""
    try:
        return json.loads(Path(left).read_text(encoding='utf8')) == json.loads(Path(right).read_text(encoding='utf8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False

def _audit_payload_collisions(work, extracted, manifest):
    """Audit every existing payload overlap before copying any bundle member.

    Existing bytes are retained.  A differing JSON serialization is accepted
    only when its parsed object is exactly equal; all other differences fail.
    """
    work=Path(work); overlaps=[]
    for name, expected in sorted(manifest.items()):
        source=Path(extracted)/safe(name)
        destination=work/'payload'/safe(name)
        if not destination.exists():
            continue
        actual=sha(destination)
        if actual==expected:
            overlaps.append({'path':name,'status':'byte_equal','sha256':actual})
            continue
        if name.lower().endswith('.json') and _semantic_json_equal(destination,source):
            overlaps.append({'path':name,'status':'json_semantically_equal_preserved','existing_sha256':actual,'bundle_sha256':expected})
            continue
        raise ValueError('restore would overwrite evidence: '+name)
    return overlaps

def verify_manifest(root, manifest):
    result={}
    for line in Path(manifest).read_text().splitlines():
        if not line.strip(): continue
        h,n=line.split(None,1); safe(n); require(n not in result,'duplicate manifest entry')
        require(sha(Path(root)/n)==h,'artifact mismatch: '+n); result[n]=h
    return result

def initialize(work):
    work=Path(work); work.mkdir(parents=True,exist_ok=False)
    for n in ('repo','cache','payload/runs','payload/history','payload/waves','exports'): (work/n).mkdir(parents=True)
    return work

def deployment(work, archive):
    dest=Path(work)/'deployment_source'
    authenticated_extract(archive,DEPLOY,dest)
    files=[p for p in dest.rglob('*') if p.is_file()]; require(len(files)==32,'deployment member count')
    entry=list(dest.rglob('kaggle_preflight_and_pilot.py')); require(len(entry)==1,'deployment entrypoint')
    source=entry[0].parents[2]; manifest={}
    for p in files:
        rel=p.relative_to(source); target=Path(work)/'repo'/rel
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,target)
        require(sha(p)==sha(target),'deployment copy corruption'); manifest[rel.as_posix()]=sha(p)
    atomic(Path(work)/'deployment.json',manifest)
    return manifest

def exclusion(df, roots):
    forbidden=set()
    for col in ('filename_lr','filename_hr'):
        require(col in df,'missing waveform metadata column')
        for rel in df.loc[df.strat_fold.eq(10),col].dropna():
            for suffix in ('.hea','.dat'): forbidden.add(PurePosixPath(str(rel)).name+suffix)
    for root in roots:
        for p in Path(root).rglob('*'):
            if p.is_file():
                require(p.name not in forbidden and p.name!='split_cache_n2158_9c7771b32884.npz','Fold-10 attached: '+str(p))

def bind_data(work, evidence, dataset, input_root, raw_archive=None):
    import pandas as pd
    work=Path(work); ev=work/('integrity_'+uuid.uuid4().hex)
    authenticated_extract(evidence,EVIDENCE,ev); verify_manifest(ev,ev/'EVIDENCE_CHECKSUMS.sha256')
    m=read(ev/'local_waveform_integrity_manifest.json')
    require(m['status']=='full_local_waveform_integrity_verified' and m['archive_sha256']==ARCHIVE and m['raw_tree_sha256']==RAW_TREE,'invalid integrity manifest')
    dataset=Path(dataset)
    if not dataset.exists():
        require(raw_archive is not None,'dataset missing: supply authenticated raw archive')
        raw=authenticated_extract(raw_archive,ARCHIVE,work/'raw')
        dbs=list(raw.rglob('ptbxl_database.csv')); require(len(dbs)==1,'metadata ambiguity'); dataset=dbs[0].parent
    for n,h in m['metadata_sha256'].items(): require(sha(dataset/n)==h,'metadata hash mismatch')
    df=pd.read_csv(dataset/'ptbxl_database.csv',index_col='ecg_id')
    exclusion(df,[input_root,dataset]) # path-only Fold-10 checks precede waveform reads
    tr=df[df.strat_fold.between(1,8)]; va=df[df.strat_fold.eq(9)]; te=df[df.strat_fold.eq(10)]
    require((len(tr),len(va))==(17418,2183),'raw cohort sizes')
    for a,b in ((tr,va),(tr,te),(va,te)): require(not(set(a.patient_id)&set(b.patient_id)),'patient overlap')
    inv=read(ev/'verified_waveform_inventory.json')
    expected={str(x)+s for x in pd.concat([tr,va]).filename_lr for s in ('.hea','.dat')}
    actual={p.relative_to(dataset).as_posix() for p in (dataset/'records100').rglob('*') if p.is_file() and p.suffix in ('.hea','.dat')}
    require(len(expected)==39202 and actual==expected and {x['relative_path'] for x in inv}==expected,'waveform membership mismatch')
    tree=hashlib.sha256()
    for x in inv:
        r=x['relative_path']; safe(r); p=dataset/r; require(p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],'local waveform mismatch')
        tree.update(r.encode()+b'\0')
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): tree.update(b)
    require(tree.hexdigest()==RAW_TREE,'raw-tree mismatch')
    atomic(work/'data.json',{'dataset':str(dataset),'evidence_sha256':EVIDENCE,'archive_sha256':ARCHIVE,'raw_tree':tree.hexdigest(),'input_root':str(input_root)})
    shutil.copytree(ev,work/'payload/history/integrity')
    return dataset

def frozen(work):
    work=Path(work)
    for r,h in read(work/'deployment.json').items(): require(sha(work/'repo'/r)==h,'frozen deployment changed')
    sys.path.insert(0,str(work/'repo'))
    mod=importlib.import_module('src.phase2.dataset_compat')
    require(Path(mod.__file__).resolve().is_relative_to((work/'repo').resolve()),'wrong imported repository; restart kernel')
    return mod

def cache_gate(work, historical):
    import numpy as np
    work=Path(work); mod=frozen(work); dataset=Path(read(work/'data.json')['dataset'])
    df,_=mod.load_ptbxl_multilabel_metadata(dataset); tr,va=mod.create_train_val_splits_no_test(df)
    require((len(tr),len(va))==(17084,2146),'diagnostic cohort sizes')
    saved=mod.read_wfdb_signal
    def forbidden(*a,**kw): raise RuntimeError('unexpected waveform read during cache-hit diagnostic')
    mod.read_wfdb_signal=forbidden
    try:
        for frame in (tr,va):
            ids=frame.index.values.astype(np.int64); key=hashlib.md5(np.ascontiguousarray(ids).tobytes()).hexdigest()[:12]
            name=f'split_cache_n{len(frame)}_{key}.npz'; require(name in CACHES,'cache key mismatch')
            hits=list(Path(historical).rglob(name)); require(len(hits)==1 and sha(hits[0])==CACHES[name],'cache authentication failed')
            dst=work/'cache'/name
            if dst.exists(): require(sha(dst)==CACHES[name],'existing cache changed')
            else: shutil.copy2(hits[0],dst)
            require(sha(dst)==CACHES[name],'copied cache changed')
            x,y,got=mod.load_preprocessed_split_arrays(frame,data_dir=dataset,cache_dir=work/'cache',normalization='per_record_zscore',max_workers=4)
            require(np.array_equal(got,ids) and x.shape==(len(frame),12,1000),'cache hit output mismatch')
            del x,y,got
    finally: mod.read_wfdb_signal=saved
    atomic(work/'cache.json',CACHES)

def verify_run(run, rid, reference):
    import numpy as np
    run=Path(run); m=read(run/'COMPLETED.json')
    require(all(m.get(k)==v for k,v in FIXED.items()) and m['model']==MODELS[rid],'run configuration mismatch '+rid)
    for n in ('COMPLETED.json','best_model.pth'): require(sha(run/n)==(run/(n+'.sha256')).read_text().split()[0],'sidecar mismatch')
    hashes=verify_manifest(run,run/'artifact_checksums.sha256')
    for n,k in [('best_model.pth','best_ckpt_sha256'),('best_val_probs.npz','best_val_probs_sha256'),('training_history.csv','history_csv_sha256')]: require(n in hashes and hashes[n]==m[k],'completion hash mismatch')
    with (run/'training_history.csv').open() as f: hist=list(csv.DictReader(f))
    require(len(hist)==len(m['epoch_timings'])==2,'two epochs required')
    for i,(row,timing) in enumerate(zip(hist,m['epoch_timings']),1):
        require(timing['epoch']==i and timing['timing_phase']==('warmup' if i==1 else 'measured'),'epoch ordering')
        require(all(row[k]==str(v) for k,v in timing.items()),'history/marker mismatch')
        for k in ('train_time_sec','val_time_sec','epoch_time_sec','host_rss_mb','peak_gpu_mem_mb','cpu_util_pct'):
            require(math.isfinite(float(timing[k])) and float(timing[k])>=0,'invalid timing')
        require(timing['train_time_sec']>0 and timing['val_time_sec']>0,'zero throughput denominator')
    with np.load(run/'best_val_probs.npz',allow_pickle=False) as z:
        require(z['probs'].shape==z['targets'].shape==(2146,5) and z['ecg_ids'].shape==(2146,),'prediction shape')
        require(len(set(z['ecg_ids'].tolist()))==2146 and np.isfinite(z['probs']).all() and ((z['probs']>=0)&(z['probs']<=1)).all(),'prediction values')
        require(np.isin(z['targets'],[0,1]).all() and z['thresholds'].shape==(5,) and bool(z['is_pilot_only']),'prediction labels/semantics')
        require(np.isfinite(z['thresholds']).all() and ((z['thresholds']>=0)&(z['thresholds']<=1)).all(),'invalid thresholds')
        require(np.array_equal(z['ecg_ids'],reference[0]) and np.array_equal(z['targets'],reference[1]),'prediction IDs/targets differ from authenticated validation cache')
    return m

def history(work, archive):
    work=Path(work); src=authenticated_extract(archive,THERMAL,work/'thermal_source')
    roots=list(src.rglob('pilot_ptbxl_out')); require(len(roots)==1,'thermal inventory')
    root=roots[0]
    inventory={}
    reference=validation_reference(work)
    for rid in RETAINED:
        run=root/'arm_a_single'/rid; verify_run(run,rid,reference)
        for p in run.rglob('*'):
            if p.is_file(): inventory[p.relative_to(root/'arm_a_single').as_posix()]=sha(p)
        shutil.copytree(run,work/'payload/runs'/rid)
    inc=root/'arm_a_single/arm_a_inception'
    require(sorted(p.name for p in inc.iterdir())==['worker.log'],'unexpected InceptionTime state')
    shutil.copytree(root,work/'payload/history/thermal')
    atomic(work/'payload/history/retained_inventory.json',inventory)
    verify_retained(work)
    atomic(work/'historical.json',{'thermal_sha256':THERMAL,'runs':RETAINED})

def export_bundle(work, label):
    work=Path(work); root=work/'payload'; out=work/'exports'/(label+'_'+uuid.uuid4().hex)
    files=sorted(p for p in root.rglob('*') if p.is_file() and not p.name.startswith('.tmp_'))
    require(not any(p.suffix in ('.zip','.bin') for p in files),'nested bundle forbidden')
    manifest={p.relative_to(root).as_posix():sha(p) for p in files}
    tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n in manifest: z.write(root/n,n)
        z.writestr('BUNDLE_MANIFEST.json',json.dumps(manifest,sort_keys=True))
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()),'export verification')
    zip_path=out.with_suffix('.zip'); os.replace(tmp,zip_path)
    bin_path=out.with_suffix('.bin'); shutil.copy2(zip_path,bin_path)
    digest=sha(zip_path); require(sha(bin_path)==digest,'transport mismatch')
    zip_path.with_suffix('.zip.sha256').write_text(digest+'  '+zip_path.name+'\n')
    return {'zip':str(zip_path),'bin':str(bin_path),'sha256':digest}

def restore_bundle(work, archive, registered_hash):
    work=Path(work); tmp=work/('restore_'+uuid.uuid4().hex)
    authenticated_extract(archive,registered_hash,tmp); manifest=read(tmp/'BUNDLE_MANIFEST.json')
    require(set(manifest)=={p.relative_to(tmp).as_posix() for p in tmp.rglob('*') if p.is_file() and p.name!='BUNDLE_MANIFEST.json'},'bundle inventory mismatch')
    for n,h in manifest.items(): safe(n); require(sha(tmp/n)==h,'bundle payload corruption')
    require(read(tmp/'binding.json')==scientific_binding()==read(work/'binding.json'),'wrong complete scientific binding')
    verify_retained(work,tmp)
    if (work/'payload/history/retained_inventory.json').exists(): verify_retained(work)
    reference=validation_reference(work)
    waves={};failed=[]
    for w,jobs in WAVES.items():
        status=tmp/'waves'/w/'result.json'
        if status.exists():
            m=read(status)
            require(m['status'] in ('success','failed') and m['wave']==w,'invalid wave manifest')
            if m['status']=='success':
                require(m.get('cleanup_verified') is True,'unverified worker cleanup')
                for rid,gpu in jobs: verify_run(tmp/'runs'/rid,rid,reference)
                waves[w]=registered_hash
            else: failed.append(w)
    for run in (tmp/'runs').iterdir():
        require(run.is_dir() and run.name in MODELS,'unknown run')
        owner=next((w for w,jobs in WAVES.items() if run.name in dict(jobs)),None)
        if run.name in RETAINED or owner in waves: verify_run(run,run.name,reference)
        else: require(owner in failed,'partial artifact without failure manifest')
    overlaps=_audit_payload_collisions(work,tmp,manifest)
    for n in manifest:
        dst=work/'payload'/n
        if not dst.exists(): dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(tmp/n,dst)
    verify_retained(work)
    atomic(work/'external_receipt.json',waves)
    atomic(work/'restoration_audit.json',{'bundle_sha256':registered_hash,'successful_waves':list(waves),'failed_waves':failed,'audit_only':bool(failed),'automatic_retry_authorized':False,'payload_overlaps':overlaps})
    if (tmp/'final_review.json').exists():
        require(not failed and set(waves)==set(WAVES),'final bundle is incomplete')
        atomic(work/'final_recovery_receipt.json',{'bundle_sha256':registered_hash,'source_workspace':read(tmp/'final_review.json')['source_workspace']})
    return waves

def migrate_existing_w1(work, archive, registered_hash):
    """Repair a live Cell 1 workspace using only missing authenticated W1 files.

    The function verifies the live binding and retained inventory first, then
    delegates to restore_bundle. Existing files are never replaced; only
    authenticated members absent from the live payload are copied. A migration
    audit records the before/after identities and every overlap decision.
    """
    work=Path(work)
    require(read(work/'binding.json')==scientific_binding(),'pre-migration binding mismatch')
    verify_retained(work)
    before={'binding_sha256':sha(work/'binding.json'),'retained_inventory_sha256':sha(work/'payload/history/retained_inventory.json')}
    restored=restore_bundle(work,archive,registered_hash)
    require(read(work/'binding.json')==scientific_binding(),'post-migration binding mismatch')
    verify_retained(work)
    audit=read(work/'restoration_audit.json')
    result={'status':'w1_live_workspace_migrated','bundle_sha256':registered_hash,'before':before,'after':{'binding_sha256':sha(work/'binding.json'),'retained_inventory_sha256':sha(work/'payload/history/retained_inventory.json')},'payload_overlaps':audit.get('payload_overlaps',[]),'restored_waves':restored,'training_dispatched':False}
    atomic(work/'w1_migration_audit.json',result)
    return result

def _validate_w2_timeout_payload(root, reference):
    """Validate the two preserved pre-dispatch W2 failures and W1 pilots."""
    root=Path(root)
    require((root/'waves/W1/result.json').exists(),'W1 result missing from timeout bundle')
    w1=read(root/'waves/W1/result.json')
    require(w1.get('status')=='success' and w1.get('cleanup_verified') is True,'W1 pilot is not a verified success')
    require(set(p.name for p in (root/'runs').iterdir())==set(RETAINED+['arm_a_inception']),'four completed W1 pilots required')
    for rid,gpu in WAVES['W1']: verify_run(root/'runs'/rid,rid,reference)
    w2=root/'waves/W2'; current=read(w2/'result.json')
    require(current.get('status')=='failed' and current.get('dispatch_started') is False,'current W2 attempt was dispatched')
    require(current.get('worker_launch_count')==0 and current.get('worker_absence_verified') is True and current.get('cleanup_verified') is True,'current W2 absence/cleanup evidence invalid')
    require(current.get('execution_wall_seconds') is None and current.get('readiness_threshold_c')==70 and current.get('readiness_timeout_sec')==180,'current W2 readiness metadata mismatch')
    require('thermal readiness timeout' in str(current.get('error','')),'current W2 is not the authenticated readiness timeout')
    require((w2/'recovery_authorization.json').exists() and read(w2/'recovery_authorization.json').get('automatic_retry') is False,'automatic retry authorization present')
    require(not any(p.name.startswith('arm_b_') for p in (root/'runs').iterdir()),'W2 run artifacts unexpectedly present')
    rows=[]
    for line in (w2/'telemetry.jsonl').read_text().splitlines():
        if line.strip(): rows.append(json.loads(line))
    require(rows,'current W2 telemetry missing')
    for row in rows: safe_sample(row,82,[0,1])
    history=sorted((root/'wave_attempt_history/W2').iterdir()) if (root/'wave_attempt_history/W2').exists() else []
    require(len(history)==1,'expected exactly one archived prior W2 attempt')
    attempt=history[0]; manifest=read(attempt/'IMMUTABLE_ATTEMPT_MANIFEST.json')
    require(manifest.get('source_status')=='failed' and manifest.get('automatic_retry') is False,'archived W2 attempt manifest invalid')
    require(set(manifest.get('files',{}))=={'terminal.json','wave/prelaunch_recovery_attestation.json','wave/result.json','wave/telemetry.jsonl'},'archived W2 inventory mismatch')
    for name,digest in manifest['files'].items(): require(sha(attempt/safe(name))==digest,'archived W2 evidence checksum mismatch')
    old=read(attempt/'wave/result.json'); old_terminal=read(attempt/'terminal.json'); attestation=read(attempt/'wave/prelaunch_recovery_attestation.json')
    require(old.get('status')=='failed' and old.get('cleanup_verified') is True and old.get('worker_identities')==[] and old.get('execution_wall_seconds') is None,'archived W2 result invalid')
    require(old_terminal.get('status')=='failed' and old_terminal.get('cleanup_verified') is True,'archived W2 terminal invalid')
    require(attestation.get('status')=='passed' and attestation.get('training_artifacts_absent') is True and attestation.get('process_scan_complete') is True,'archived W2 attestation invalid')
    return {'w1_runs':4,'archived_w2_attempts':1,'current_w2_attempts':1,'current_w2_telemetry_samples':len(rows),'automatic_retry_authorized':False}

def restore_w2_timeout_bundle(work, archive, registered_hash):
    """Restore the authenticated W2 timeout evidence without dispatching."""
    work=Path(work); require(registered_hash=='e889429b5086d4815abddc18eb236ff367d13ba7ec602e1af925e0060fc550d2','unexpected W2 timeout bundle hash')
    restored=restore_bundle(work,archive,registered_hash)
    reference=validation_reference(work)
    audit=_validate_w2_timeout_payload(work/'payload',reference)
    result={'status':'w2_timeout_evidence_restored','bundle_sha256':registered_hash,'restored_waves':restored,**audit,'training_dispatched':False,'phase2_2_authorized':False}
    atomic(work/'w2_timeout_recovery_audit.json',result)
    return result

def sample():
    import psutil
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],text=True,timeout=5)
    rows=[]
    for line in output.strip().splitlines():
        v=[float(x.strip()) for x in line.split(',')]; rows.append(dict(zip(['gpu','temp','util','mem','total','power'],v)))
    return {'gpus':rows,'cpu':psutil.cpu_percent(),'ram_used':psutil.virtual_memory().used,'disk_free':shutil.disk_usage('/kaggle/working').free/2**30}

def safe_sample(s, limit=82, assigned_gpus=None):
    """Validate both-GPU telemetry, with an optional readiness subset.

    Both GPUs are always sampled and must be finite.  Readiness limits apply
    only to the GPUs assigned to the requested wave; the 82 C execution limit
    remains global when the default limit is used.
    """
    require(len(s['gpus'])==2 and {r['gpu'] for r in s['gpus']}=={0,1},'missing/duplicate GPU telemetry')
    require(all(math.isfinite(float(v)) for r in s['gpus'] for v in r.values()) and all(math.isfinite(float(s[k])) for k in ('cpu','ram_used','disk_free')),'nonfinite telemetry')
    require(s['disk_free']>10 and all(r['temp']<82 for r in s['gpus']),'thermal/disk safety stop')
    selected={0,1} if assigned_gpus is None else set(assigned_gpus)
    require(selected <= {0,1} and selected,'invalid assigned GPU set')
    return all(next(r for r in s['gpus'] if r['gpu']==gpu)['temp']<=limit for gpu in selected)

class WorkerTracker:
    """Continuously retain PID/create-time identities, including escaped groups.

    A per-wave environment token also discovers inherited workers after parent exit.
    Run exclusively in this notebook; workers must retain the inherited token.
    """
    def __init__(self):
        self.token=uuid.uuid4().hex; self.identities={}; self.roots=[]
        self.lock=threading.RLock(); self.stop=threading.Event(); self.error=None
        self.thread=threading.Thread(target=self._monitor,daemon=True)
        self.thread.start()
    def add(self,p):
        import psutil
        with self.lock:
            self.roots.append(p.pid)
            try: self.identities[p.pid]=psutil.Process(p.pid).create_time()
            except psutil.NoSuchProcess: pass
        self.scan()
    def scan(self):
        import psutil
        with self.lock:
            found=[]
            for pid,created in list(self.identities.items()):
                try:
                    p=psutil.Process(pid)
                    if p.create_time()==created: found.extend(p.children(recursive=True))
                except psutil.NoSuchProcess: pass
            for p in psutil.process_iter():
                try:
                    if p.environ().get('STAGE_B_WORKER_TOKEN')==self.token: found.append(p)
                except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            for p in found:
                try: self.identities[p.pid]=p.create_time()
                except psutil.NoSuchProcess: pass
    def _monitor(self):
        try:
            while not self.stop.wait(.05): self.scan()
        except BaseException as e: self.error=repr(e)
    def live(self):
        import psutil
        result=[]
        with self.lock:
            for pid,created in self.identities.items():
                try:
                    p=psutil.Process(pid)
                    if p.create_time()==created and p.status()!=psutil.STATUS_ZOMBIE: result.append(p)
                except psutil.NoSuchProcess: pass
        return result
    def close(self):
        self.stop.set();self.thread.join(timeout=5)
        require(not self.thread.is_alive() and self.error is None,'worker tracker failure: '+str(self.error))

def cleanup(processes, tracker=None):
    import psutil
    errors=[]
    if tracker is None:
        tracker=WorkerTracker()
        for p in processes: tracker.add(p)
    try:
        # Signal authenticated PID/create-time identities individually. This also
        # handles detached/reparented workers; process-group membership is irrelevant.
        for action in ('terminate','kill'):
            deadline=time.monotonic()+3; signalled=set()
            while True:
                try: tracker.scan()
                except BaseException as e: errors.append(repr(e))
                live=tracker.live()
                if not live: break
                for child in live:
                    try:
                        identity=(child.pid,child.create_time())
                        if identity not in signalled:
                            getattr(child,action)();signalled.add(identity)
                    except psutil.NoSuchProcess: pass
                    except BaseException as e: errors.append(repr(e))
                if time.monotonic()>=deadline: break
                time.sleep(.05)
        # Always attempt every root, even when descendant enumeration/signals fail.
        for p in processes:
            try:
                if p.poll() is None: p.kill()
                p.wait(timeout=3)
            except BaseException as e: errors.append(repr(e))
        try: tracker.scan()
        except BaseException as e: errors.append(repr(e))
        require(not tracker.live(),'tracked descendants still running')
    finally:
        try: tracker.close()
        except BaseException as e: errors.append(repr(e))
    require(not errors,'worker cleanup failed '+str(errors))

def run_wave(work,w,approved=False,telemetry=sample,command_factory=None,cool_interval=30,stable_samples=5,poll=2,readiness_timeout=READINESS_TIMEOUT_SEC,readiness_threshold=THERMAL_POLICY['active_readiness_c'],readiness_policy_approved=False):
    require(approved is True,'explicit wave approval required')
    require(w in WAVES,'unknown wave');work=Path(work)
    require(math.isfinite(readiness_timeout) and 0<readiness_timeout<=180,'readiness timeout must be bounded by 180s')
    require(readiness_threshold==THERMAL_POLICY['active_readiness_c'] or readiness_policy_approved is True,'proposed thermal policy requires explicit human approval')
    require(readiness_threshold in (65,70,75),'only reviewed 65 or explicitly approved 70/75 C policy permitted')
    if command_factory is None: require(stable_samples==5 and cool_interval==30,'five standard readiness cycles required')
    require((work/'binding.json').exists(),'B1-B3 binding missing')
    require(read(work/'binding.json')==scientific_binding(),'scientific binding mismatch')
    if command_factory is None:
        diagnostic=read(work/'linux_cleanup_diagnostic.json')
        require(sys.platform.startswith('linux') and diagnostic['status']=='passed' and diagnostic['module_sha256']==sha(__file__),'Linux cleanup diagnostic required before approval')
    _predecessor_gate(work,w)
    for rid,gpu in WAVES[w]: require(not (work/'payload/runs'/rid).exists(),'duplicate/partial run blocked')
    wd=claim_attempt(work,w)
    processes=[];logs=[];tracker=None;result={'status':'failed','wave':w,**SEGMENT,'dispatch_started':False,'worker_launch_count':0,'worker_absence_verified':False,'stage':'initializing','readiness_threshold_c':readiness_threshold,'readiness_timeout_sec':readiness_timeout};start=time.monotonic();train_start=None
    result['attempt_id']=read(wd/'recovery_authorization.json')['archive'] if (wd/'recovery_authorization.json').exists() else uuid.uuid4().hex
    try:
        progress(f'{w}: validating cache and predecessor evidence')
        tracker=WorkerTracker()
        if command_factory is None:
            frozen(work)
            for n,h in CACHES.items(): require(sha(work/'cache'/n)==h,'cache changed')
        progress(f'{w}: entering thermal readiness; assigned GPUs={[gpu for _,gpu in WAVES[w]]}; threshold={readiness_threshold:.1f} C; timeout={readiness_timeout:.0f}s')
        with (wd/'telemetry.jsonl').open('w') as tel:
            stable=0
            readiness_start=time.monotonic()
            while stable<stable_samples:
                elapsed=time.monotonic()-readiness_start
                require(elapsed<readiness_timeout,'thermal readiness timeout; no worker launched')
                s=telemetry();ready=safe_sample(s,readiness_threshold,[gpu for _,gpu in WAVES[w]]);s.update(phase='cooling',time=time.time());tel.write(json.dumps(s)+'\n');tel.flush();os.fsync(tel.fileno())
                require(time.monotonic()-readiness_start<readiness_timeout,'thermal readiness timeout; no worker launched')
                stable=stable+1 if ready else 0
                temps=', '.join(f"GPU{int(r['gpu'])}={r['temp']:.1f}C/{r['util']:.0f}%" for r in s['gpus'])
                progress(f'{w}: readiness {temps}; elapsed={elapsed:.1f}s; passing={stable}/{stable_samples}; remaining={max(0.0,readiness_timeout-elapsed):.1f}s')
                if stable<stable_samples: time.sleep(min(cool_interval,max(0,readiness_timeout-(time.monotonic()-readiness_start))))
            result['cooling_seconds']=time.monotonic()-readiness_start; result['stage']='dispatching'; progress(f'{w}: readiness passed; dispatching {len(WAVES[w])} worker(s)')
            train_start=time.monotonic()
            for rid,gpu in WAVES[w]:
                if command_factory is None:
                    from src.phase2.dual_gpu_orchestrator import _build_worker_cmd
                    cmd=_build_worker_cmd({'run_id':rid,'model':MODELS[rid],'seed':42},dict(epochs=2,batch_size=16,cpu_threads_per_worker=2,io_workers=4,snapshot_epochs='',data_dir=read(work/'data.json')['dataset'],cache_dir=str(work/'cache'),is_pilot=True),work/'payload/runs')
                else: cmd=command_factory(rid,gpu)
                atomic(wd/(rid+'_command.json'),cmd)
                log=(wd/(rid+'.log')).open('w');logs.append(log)
                result['dispatch_started']=True
                processes.append(subprocess.Popen(cmd,cwd=work/'repo',env={**os.environ,'STAGE_B_WORKER_TOKEN':tracker.token,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'},stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
                result['worker_launch_count']+=1
                tracker.add(processes[-1])
            result['stage']='training'; progress(f'{w}: worker launch complete; training telemetry active')
            offsets={}
            while True:
                require(tracker.error is None,'worker tracker failed: '+str(tracker.error))
                s=telemetry();safe_sample(s);s.update(phase='execution',time=time.time());tel.write(json.dumps(s)+'\n');tel.flush();os.fsync(tel.fileno())
                for log in logs:
                    with open(log.name,errors='replace') as f:
                        f.seek(offsets.get(log.name,0));print(f.read(),end='');offsets[log.name]=f.tell()
                codes=[p.poll() for p in processes]
                progress(f'{w}: training poll returncodes={codes}')
                require(all(c in (None,0) for c in codes),'worker failed '+str(codes))
                if all(c is not None for c in codes): break
                require(time.monotonic()-train_start<7200,'wave timeout')
                time.sleep(poll)
        for rid,gpu in WAVES[w]: verify_run(work/'payload/runs'/rid,rid,validation_reference(work))
        result['status']='success'; result['stage']='completed'; progress(f'{w}: training artifacts verified')
    except BaseException as e: result['error']=repr(e)
    finally:
        progress(f'{w}: cleanup starting')
        try: cleanup(processes,tracker);result['cleanup_verified']=True
        except BaseException as e: result.update(status='failed',cleanup_verified=False,cleanup_error=repr(e))
        if tracker is not None:
            result['worker_identities']=[{'pid':p,'created':t} for p,t in tracker.identities.items()]
            try: tracker.close()
            except BaseException as e: result.update(status='failed',tracker_error=repr(e))
        for log in logs: log.close()
        result['execution_wall_seconds']=None if train_start is None else time.monotonic()-train_start
        result['worker_absence_verified']=bool(result.get('worker_launch_count',0)==0 and not processes and result.get('cleanup_verified') is True)
        try:
            verify_retained(work)
        except BaseException as e: result.update(status='failed',retained_error=repr(e))
        atomic(wd/'result.json',result)
        result['stage']='evidence_export'; progress(f'{w}: exporting evidence')
        try: result['export']=export_bundle(work,w)
        except BaseException as e: result['export_error']=repr(e)
        atomic(work/(w+'_terminal.json'),result)
        progress(f'{w}: terminal manifest written; export={"passed" if "export" in result else "failed"}')
    require(result['status']=='success' and 'export' in result,'wave stopped: '+json.dumps(result))
    return result

def finalize(work):
    work=Path(work)
    for w in WAVES: require(read(work/'payload/waves'/w/'result.json')['status']=='success','incomplete wave')
    require(set(p.name for p in (work/'payload/runs').iterdir())==set(MODELS),'eight unique runs required')
    verify_retained(work)
    result={**SEGMENT,'source_workspace':work.name,'stage_b_accepted':False,'status':'generated_pending_independent_recovery','runs':{rid:verify_run(work/'payload/runs'/rid,rid,validation_reference(work)) for rid in MODELS},'phase2_2_authorized':False}
    atomic(work/'payload/final_review.json',result)
    return export_bundle(work,'final_review')

def accept_final_recovery(work):
    """Evidence recovery acceptance only; scientific/human and Phase 2.2 gates stay closed."""
    work=Path(work); receipt=read(work/'final_recovery_receipt.json')
    require(receipt['source_workspace']!=work.name,'independent fresh workspace required')
    waves=read(work/'external_receipt.json')
    require(set(waves)==set(WAVES) and all(h==receipt['bundle_sha256'] for h in waves.values()),'authenticated W3/final persistence required')
    verify_retained(work)
    for w in WAVES: require(read(work/'payload/waves'/w/'result.json')['status']=='success','failed wave')
    require(set(p.name for p in (work/'payload/runs').iterdir())==set(MODELS),'eight unique runs required')
    for rid in MODELS: verify_run(work/'payload/runs'/rid,rid,validation_reference(work))
    result={'status':'independent_final_recovery_verified','bundle_sha256':receipt['bundle_sha256'],'stage_b_human_acceptance':False,'phase2_2_authorized':False,**SEGMENT}
    atomic(work/'FINAL_RECOVERY_VERIFICATION.json',result)
    return result

def linux_cleanup_diagnostic(work):
    """No models/data: escaped child ignores TERM after its parent exits."""
    work=Path(work); result={'status':'failed','module_sha256':sha(__file__),'no_training':True}
    require(sys.platform.startswith('linux'),'Linux diagnostic must run on Kaggle; Windows cannot validate it')
    tracker=WorkerTracker(); processes=[]
    try:
        child="import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)"
        parent="import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',sys.argv[1]],start_new_session=True);time.sleep(.5)"
        p=subprocess.Popen([sys.executable,'-c',parent,child],env={**os.environ,'STAGE_B_WORKER_TOKEN':tracker.token},start_new_session=True)
        processes.append(p);tracker.add(p);p.wait(timeout=10);tracker.scan()
        require(len(tracker.identities)>=2 and tracker.live(),'escaped descendant not observed')
        cleanup(processes,tracker)
        require(not tracker.live(),'diagnostic descendant survived')
        result['status']='passed'
    except BaseException as e: result['error']=repr(e)
    finally:
        try: cleanup(processes,tracker)
        except BaseException as e: result.update(status='failed',cleanup_error=repr(e))
        try: tracker.close()
        except BaseException as e: result.update(status='failed',tracker_error=repr(e))
        result['worker_identities']=[{'pid':p,'created':t} for p,t in tracker.identities.items()]
        atomic(work/'linux_cleanup_diagnostic.json',result)
    require(result['status']=='passed','Linux cleanup diagnostic failed: '+json.dumps(result))
    return result
