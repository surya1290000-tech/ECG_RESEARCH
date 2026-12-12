"""CUDA-free evaluation supervisor reusing accepted descendant tracker/cleanup."""
from pathlib import Path
import os,sys,time,json,math,shutil,subprocess,importlib.util
from integrity import sha,require,atomic,guard,package
PILOT_SHA='591b938dbadd20e782e163d3a07a41559ff719704dd42be97386bc8079914d24'
def controller(path):
    require(sha(path)==PILOT_SHA,'cleanup implementation hash')
    s=importlib.util.spec_from_file_location('accepted_cleanup',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sample(work):
    import psutil
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],text=True,timeout=5)
    gpus=[dict(zip(['gpu','temp','util','mem','total','power'],map(float,line.split(',')))) for line in output.strip().splitlines()]
    return dict(gpus=gpus,cpu=psutil.cpu_percent(),ram_used=psutil.virtual_memory().used,disk_free=shutil.disk_usage(work).free/2**30)
def safe(s,assigned,readiness=False,expected=None):
    require(s['gpus'] and len({g['gpu'] for g in s['gpus']})==len(s['gpus']),'GPU telemetry identity')
    if expected is not None:require({g['gpu'] for g in s['gpus']}==set(expected),'missing GPU telemetry')
    require(all(math.isfinite(float(v)) for g in s['gpus'] for v in g.values()) and all(math.isfinite(float(s[k])) for k in ('cpu','ram_used','disk_free')),'finite telemetry required')
    require(s['disk_free']>10 and all(g['temp']<82 for g in s['gpus']),'global thermal/disk stop')
    require(set(assigned)<={g['gpu'] for g in s['gpus']},'assigned GPU absent')
    return all(g['temp']<=65 for g in s['gpus'] if g['gpu'] in assigned) if readiness else True
def cuda_free():
    t=sys.modules.get('torch');require(not(t and t.cuda.is_initialized()),'supervisor CUDA context forbidden')
def verify_implementation():
    root=Path(__file__).parent;manifest=root/'FILES.sha256.json'
    for n,h in json.loads(manifest.read_text()).items():require(sha(root/n)==h,'evaluation implementation changed')
    return sha(manifest)
def monitored(command,out,cleanup_module,assigned=(0,),timeout=3600,synthetic=False):
    """Internal worker loop; public dispatch authenticates and authorizes first."""
    cuda_free();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    ac=controller(cleanup_module);tracker=None;children=[];result=dict(status='failed',cleanup_verified=False,worker_launch_count=0,synthetic_only=synthetic)
    log=None;start=None;last=time.monotonic()
    try:
        tracker=ac.WorkerTracker();stable=0;start=time.monotonic();identity=None
        with (out/'telemetry.jsonl').open('x') as tel:
            while stable<5:
                require(time.monotonic()-start<180,'readiness timeout')
                require(tracker.error is None,'tracker failure')
                s=sample(out);ids={g['gpu'] for g in s['gpus']}
                if identity is None:identity=ids
                ok=safe(s,assigned,True,identity);stable=stable+1 if ok else 0
                tel.write(json.dumps(dict(phase='readiness',sample=s))+'\n');tel.flush();os.fsync(tel.fileno())
                print('Readiness',stable,'/5',s,flush=True)
                if stable<5:time.sleep(30)
            tracker.scan();require(tracker.error is None,'tracker failure before launch')
            log=(out/'worker.log').open('x');offset=0
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(map(str,assigned)),'STAGE_B_WORKER_TOKEN':tracker.token,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})
            children.append(child);tracker.add(child);result['worker_launch_count']=1;start=time.monotonic();last=start
            while True:
                require(tracker.error is None,'tracker failure');require(time.monotonic()-last<15,'telemetry stale');last=time.monotonic()
                s=sample(out);safe(s,assigned,expected=identity)
                tel.write(json.dumps(dict(phase='execution',sample=s))+'\n');tel.flush();os.fsync(tel.fileno())
                with open(log.name) as f:f.seek(offset);print(f.read(),end='',flush=True);offset=f.tell()
                code=child.poll();require(code in (None,0),'worker failed')
                if code==0:break
                require(time.monotonic()-start<timeout,'worker watchdog timeout');time.sleep(2)
        ac.cleanup(children,tracker);tracker=None;result.update(status='success',cleanup_verified=True)
    except BaseException as e:result['error']=repr(e)
    finally:
        if tracker is not None:
            try:
                with tracker.lock:result['worker_identities']=[dict(pid=p,created=t) for p,t in tracker.identities.items()]
                ac.cleanup(children,tracker);result['cleanup_verified']=True
            except BaseException as e:result.update(status='failed',cleanup_error=repr(e),cleanup_verified=False)
        if log:
            try:log.close()
            except BaseException as e:result.update(status='failed',log_close_error=repr(e))
        atomic(out/'execution.json',result)
        # Export is outside attempt; partial evidence survives cleanup errors.
        try:
            bundle=package(out,out.parent/(out.name+'_evidence.bin'));atomic(out.parent/(out.name+'_export.json'),bundle)
        except BaseException as e:atomic(out.parent/(out.name+'_export_failure.json'),dict(error=repr(e)))
    require(result['status']=='success' and result['cleanup_verified'],'failed immutable attempt; no automatic retry: '+json.dumps(result))
    return result

def dispatch(config,job,condition,out,cleanup_module,profile_repetition=None):
    from evaluator import load_manifest
    c=json.loads(Path(config).read_text());guard(c['authorization'],'inference',out);guard(c['authorization'],'fold10',out) if profile_repetition is None else guard(c['authorization'],'profiling',out)
    m=load_manifest(c['manifest'],c['manifest_sha256']);require(job in {j['id'] for j in m['checkpoints']},'unknown job')
    diagnostic=json.loads(Path(c['diagnostic']).read_text())
    require(diagnostic['status']=='passed' and diagnostic['module_sha256']==PILOT_SHA and diagnostic['supervisor_sha256']==sha(__file__),'current Linux cleanup diagnostic required')
    require(diagnostic.get('implementation_manifest_sha256')==verify_implementation(),'diagnostic implementation binding changed')
    worker=Path(out)/'payload'
    cmd=[sys.executable,str(Path(__file__).with_name('evaluator.py')),'--config',str(config),'--job',job,'--condition',condition,'--out',str(worker)]
    if profile_repetition is not None:cmd+=['--profile-repetition',str(profile_repetition)]
    return monitored(cmd,out,cleanup_module)

def diagnostics(work,cleanup_module):
    cuda_free();binding=verify_implementation();ac=controller(cleanup_module);r=ac.linux_cleanup_diagnostic(Path(work));require(r['status']=='passed','Linux cleanup failed');r.update(supervisor_sha256=sha(__file__),implementation_manifest_sha256=binding);atomic(Path(work)/'EVALUATION_LINUX_DIAGNOSTIC.json',r);return r

def unit_order(manifest):return [j['id'] for j in sorted(manifest['checkpoints'],key=lambda j:(j['kind']!='selected',j['id']))]

def run_next(config,root,cleanup_module):
    """One checkpoint, all prespecified conditions, one readiness interval."""
    from evaluator import load_manifest
    c=json.loads(Path(config).read_text());guard(c['authorization'],'fold10',root)
    m=load_manifest(c['manifest'],c['manifest_sha256']);root=Path(root);ledger_path=root/'registry.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else [];order=unit_order(m)
    require(len(ledger)<=len(order),'registry exceeds frozen inventory')
    for i,r in enumerate(ledger):
        require(r['job_id']==order[i] and r['manifest_sha256']==c['manifest_sha256'],'external recovery registry order/binding')
        receipt=json.loads((root/'receipts'/f'{i:02d}.json').read_text());require(receipt==r,'external receipt changed')
        for n,h in r['files'].items():require(sha(root/'attempts'/r['job_id']/n)==h,'retained recovered evaluation changed')
    require(len(ledger)<len(order),'all checkpoints completed')
    job=order[len(ledger)]
    return dispatch(config,job,'all',root/'attempts'/job,cleanup_module)

def authenticate_unit(config,root,archive,external_sha):
    """External hash must come from independent saved/downloaded verification."""
    from integrity import restore,canonical
    from evaluator import load_manifest,load_data
    from analysis import aligned
    import numpy as np
    import uuid,hashlib
    c=json.loads(Path(config).read_text());guard(c['authorization'],'fold10',root);m=load_manifest(c['manifest'],c['manifest_sha256']);root=Path(root)
    reference=load_data(c['data'],c['authorization'])
    ledger=json.loads((root/'registry.json').read_text()) if (root/'registry.json').exists() else []
    order=unit_order(m);require(len(ledger)<len(order),'registry complete')
    stage=root/('recovery_'+uuid.uuid4().hex);files=restore(archive,external_sha,stage)
    ex=json.loads((stage/'execution.json').read_text());r=json.loads((stage/'payload/result.json').read_text())
    require(ex['status']=='success' and ex['cleanup_verified'] and r['status']=='success','failure evidence only; no progression/retry')
    require(r['job_id']==order[len(ledger)] and r['protocol_sha256']==hashlib.sha256(canonical(m)).hexdigest() and r['synthetic_only'] is False,'restored unit identity')
    job=next(j for j in m['checkpoints'] if j['id']==r['job_id']);conditions={'clean'}|({x['id'] for x in m['protocol']['signals']['perturbations']} if job['kind']=='selected' else set())
    require({p.name for p in (stage/'payload').iterdir() if p.is_dir()}==conditions,'complete condition inventory')
    for condition in conditions:
        p=stage/'payload'/condition;rr=json.loads((p/'result.json').read_text());require(rr['status']=='success' and rr['checkpoint_sha256']==job['checkpoint_sha256'],'condition identity')
        require(rr['protocol_sha256']==r['protocol_sha256'] and rr['synthetic_only'] is False,'condition protocol binding')
        for n,h in rr['files'].items():require(sha(p/n)==h,'condition hash')
        require('predictions.npz' in rr['files'],'prediction artifact mandatory')
        with np.load(p/'predictions.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
        aligned(a,reference);require(np.array_equal(a['thresholds'],job['thresholds']),'restored thresholds changed')
    dest=root/'attempts'/r['job_id']
    for n,h in files.items():require(not (dest/n).exists() or sha(dest/n)==h,'evidence overwrite blocked')
    for n in files:
        target=dest/n;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(stage/n,target)
    receipt=dict(job_id=r['job_id'],manifest_sha256=c['manifest_sha256'],bundle_sha256=external_sha,files=files)
    atomic(root/'receipts'/f'{len(ledger):02d}.json',receipt);ledger.append(receipt);atomic(root/'registry.json',ledger)
    return receipt
