"""PROPOSED deadline subset. Never changes parent40-job preparation.
Activation and dispatch require separate explicit protocol authorization.
"""
from pathlib import Path
import json,shutil,sys,subprocess,os,math,datetime
import variant_runtime as vr
BASE_API=vr.api
BASE_CHECK=vr.check_plan
IDS=('P1_GMP','N2_FIXED_MV','L1_WEIGHTED_BCE')
SEEDS=(42,123,2024,3407,7777)
def jobs_from(parent):
    jobs=[]
    for stage,pair in enumerate((IDS[:2],)):
        for i,seed in enumerate(SEEDS):
            for slot,condition in enumerate(pair):
                match=[j for j in parent['jobs'] if j['condition_id']==condition and j['seed']==seed]
                vr.require(len(match)==1,'exact parent condition/seed required')
                jobs.append({**match[0],'pair':len(jobs)//2,'gpu':(i+slot+stage)%2})
    for i,seed in enumerate(SEEDS):
        match=[j for j in parent['jobs'] if j['condition_id']==IDS[2] and j['seed']==seed]
        vr.require(len(match)==1,'exact weighted seed inventory')
        jobs.append({**match[0],'pair':len(jobs)//2,'gpu':(i%2+i//2)%2})
    vr.require(len(jobs)==15 and len({j['run_id'] for j in jobs})==15,'scope inventory')
    return jobs

def check(root,ac,work=None):
    root=Path(root);p=vr.read(root/'prepared/plan.json');source=Path(p['deadline_scope']['parent'])
    original=BASE_CHECK(source,ac,work)
    vr.require(vr.sha(source/'prepared/plan.json')==p['deadline_scope']['parent_plan_sha256'],'parent changed')
    vr.require(p['deadline_scope']['module_sha256']==vr.sha(__file__),'scope module changed')
    vr.require(p['jobs']==jobs_from(original),'exact15 schedule/counterbalance changed')
    vr.require({k:v for k,v in p.items() if k not in ('jobs','deadline_scope')}=={k:v for k,v in original.items() if k!='jobs'},'scientific/control/cache binding changed')
    for n,h in p['controls'].items():vr.require(vr.sha(root/'prepared'/ac.safe(n))==h,'linked controls changed')
    return p

def api(core_module):
    ca=BASE_API(core_module);ca.plan_check=check
    ca.cpu=lambda mode,work,root,pilot,extra=():subprocess.run(
        [sys.executable,__file__,mode,str(work),str(root),str(pilot),str(core_module),*map(str,extra)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(Path(vr.__file__).parent)+os.pathsep+os.environ.get('PYTHONPATH','')},check=True,timeout=7200)
    return ca

def propose(work,parent,root,pilot,core_module,protocol_approved=False):
    vr.require(protocol_approved is True,'deadline protocol amendment approval required')
    ca=api(core_module);ac=ca.controller(pilot);ca.bound(work,ac);parent=Path(parent);root=Path(root)
    p=BASE_CHECK(parent,ac,work)
    vr.require(vr.read(parent/'prepared_receipt.json')['plan_sha256']==vr.sha(parent/'prepared/plan.json'),'original prepared external receipt binding')
    vr.require(vr.read(parent/'cache_receipt.json')['files']=={n:h for n,h in p['cache_hashes'].items() if n not in ac.CACHES},'original alternate cache external receipt binding')
    vr.require(not ca.registry(parent),'parent execution exists; duplicate audit required')
    vr.require(not (parent/'pairs').exists() or not any((parent/'pairs').iterdir()),'parent attempt exists; duplicate audit required')
    vr.require(not root.exists(),'existing scope or failed attempt must never be replaced')
    root.mkdir(parents=True);(root/'prepared').mkdir()
    (root/'prepared/controls').symlink_to((parent/'prepared/controls').resolve(),target_is_directory=True)
    scope={**p,'jobs':jobs_from(p),'deadline_scope':dict(parent=str(parent.resolve()),parent_plan_sha256=vr.sha(parent/'prepared/plan.json'),module_sha256=vr.sha(__file__),scope='15runs/300epochs;3conditions;five-pair stage then three-pair stage (last single GPU);not40-run completion')}
    ac.atomic(root/'prepared/plan.json',scope)
    shutil.copy2(parent/'cache_receipt.json',root/'cache_receipt.json')
    packet=root/'amendment_packet';packet.mkdir();shutil.copy2(root/'prepared/plan.json',packet/'plan.json')
    ac.atomic(packet/'parent_receipts.json',dict(prepared=vr.read(parent/'prepared_receipt.json'),caches=vr.read(parent/'cache_receipt.json')))
    return ca.pack(packet,root/'exports','deadline_amendment',ac)

def accept_amendment(work,root,pilot,core_module,archive,trusted_sha):
    ca=api(core_module);ac=ca.controller(pilot);p=check(root,ac,work)
    files=vr.authenticated_manifest(archive,trusted_sha,ac)
    vr.require(files=={n:vr.sha(Path(root)/'amendment_packet'/n) for n in ('plan.json','parent_receipts.json')},'amendment external inventory')
    ac.atomic(Path(root)/'prepared_receipt.json',dict(sha256=trusted_sha,plan_sha256=vr.sha(Path(root)/'prepared/plan.json')))

def diagnostics(work,root,pilot,core_module):
    ca=api(core_module);ac=ca.controller(pilot);ca.bound(work,ac);check(root,ac,work)
    ca.diagnostics(work,root,pilot)
    ac.atomic(Path(root)/'scope_diagnostic.json',dict(module_sha256=vr.sha(__file__),status='passed',plan_sha256=vr.sha(Path(root)/'prepared/plan.json')))

def space_budget(root,pair):
    p=vr.read(Path(root)/'prepared/plan.json');jobs=p['jobs'][2*pair:2*pair+2]
    sizes=sum((Path(root)/'prepared'/j['init']).stat().st_size for j in jobs)
    # Existing core pair:0.176GiB output +0.127GiB archive. Worst partial
    # checkpoint/export envelope:18x sum(initial-state file bytes)+64MiB.
    # Floor1GiB is above that envelope for these four existing model variants.
    return max(2**30,18*sizes+64*2**20)

def run_pair(work,root,pilot,core_module,index,authorized=False,disk_amendment_approved=False):
    vr.require(authorized is True,'exact15-run training authorization required')
    vr.require(0<=index<8,'scope has eight waves, last single GPU')
    ca=api(core_module);ac=ca.controller(pilot);p=check(root,ac,work)
    vr.require(vr.read(Path(root)/'scope_diagnostic.json')==dict(module_sha256=vr.sha(__file__),status='passed',plan_sha256=vr.sha(Path(root)/'prepared/plan.json')),'current scope Linux diagnostic required')
    vr.require(vr.read(Path(root)/'cache_receipt.json')==vr.read(Path(p['deadline_scope']['parent'])/'cache_receipt.json'),'external caches changed')
    free=shutil.disk_usage(work).free
    if disk_amendment_approved:
        vr.require(free>10*2**30+space_budget(root,index),'approved measured disk envelope cannot fit')
    else:vr.require(free>12.5*2**30,'unchanged12.5GiB launch gate blocks; do not bypass')
    stamp=Path(root)/'turnaround'/f'{index:02d}.json'
    ac.atomic(stamp,dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return ca.run_pair(work,root,pilot,index,accepted=True,authorized=True)

def authenticate_live_pair(work,root,pilot,core_module,archive,trusted_sha):
    """Independent authenticated external archive, live byte-equal evidence.
    Same artifact/scientific validators; no second writable extraction.
    """
    ca=api(core_module);ac=ca.controller(pilot);p=check(root,ac,work);reg=ca.verify_registry(root)
    files=vr.authenticated_manifest(archive,trusted_sha,ac)
    import zipfile
    with zipfile.ZipFile(archive) as z:r=json.loads(z.read('result.json'))
    i=r['pair'];vr.require(i==len(reg) and 0<=i<8 and r['previous_registry']==reg,'external predecessor/order')
    target=Path(root)/'pairs'/f'{i:02d}'
    actual={n.relative_to(target).as_posix() for n in target.rglob('*') if n.is_file()}
    vr.require(actual==set(files),'exact live inventory')
    for n,h in files.items():vr.require(vr.sha(target/ac.safe(n))==h,'live evidence differs from external archive')
    vr.require(r['status']=='success' and r['cleanup_verified'] and r['worker_launch_count']==len(p['jobs'][2*i:2*i+2]),'failed/unclean evidence cannot advance')
    vr.require(r['plan_sha256']==vr.sha(Path(root)/'prepared/plan.json') and math.isfinite(r['execution_wall_seconds']) and r['execution_wall_seconds']>0,'scientific/execution binding')
    vr.require({n.name for n in (target/'runs').iterdir()}=={j['run_id'] for j in p['jobs'][2*i:2*i+2]},'pair run inventory')
    samples=[json.loads(line) for line in (target/'telemetry.jsonl').read_text().splitlines()]
    vr.require(any(s['phase']=='execution' for s in samples),'execution telemetry missing')
    for s in samples:ac.safe_sample(s['sample'])
    ca.cpu('--verify',work,root,pilot,[i])
    ac.atomic(Path(root)/'receipts'/f'{i:02d}.json',dict(bundle_sha256=trusted_sha,files=files))
    reg.append(dict(pair=i,bundle_sha256=trusted_sha,plan_sha256=r['plan_sha256']));ac.atomic(Path(root)/'registry.json',reg)
    stamp=Path(root)/'turnaround'/f'{i:02d}.json'
    if stamp.exists():
        timing=vr.read(stamp);timing['authenticated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();ac.atomic(stamp,timing)
    return reg

if __name__=='__main__':
    mode,work,root,pilot,core_module,*rest=sys.argv[1:]
    vr.require(mode=='--verify','no direct training CLI')
    vr.check_plan=check
    vr.verify_cpu(work,root,pilot,core_module,int(rest[0]))
