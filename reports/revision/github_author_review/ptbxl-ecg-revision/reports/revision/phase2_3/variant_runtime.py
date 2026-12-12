"""Concrete ablation runtime; frozen core safety loop reused with 20-pair bound.
No torch import in the notebook. Preparation and validation are CPU children.
"""
from pathlib import Path
import inspect, importlib.util, json, os, sys, subprocess, shutil, uuid, hashlib, zipfile, stat
CORE_SHA='e1262e3655b20f1fde8e95c465466e855ccded6442dee01bd39acdc9892fad26'
from ablation_adapter import sha, validate_plan
from ablation_plan import build_plan

def require(v,m):
    if not v: raise ValueError(m)

def read(p): return json.loads(Path(p).read_text())

def implementation_hashes():
    return {n:sha(Path(__file__).with_name(n)) for n in
            ('variant_runtime.py','ablation_adapter.py','ablation_plan.py','TRAIN_ONLY_CLASS_WEIGHTS.json')}

def api(core_module):
    require(sha(core_module)==CORE_SHA,'frozen core adapter hash')
    spec=importlib.util.spec_from_file_location('accepted_core',core_module)
    ca=importlib.util.module_from_spec(spec);spec.loader.exec_module(ca)
    # Only the pair-count boundary changes. All telemetry, cleanup, failure
    # preservation and external registry code remains the accepted implementation.
    for name in ('run_pair','restore_pair'):
        source=inspect.getsource(getattr(ca,name))
        require(source.count('0<=index<10')==1,'unexpected accepted safety source')
        exec(compile(source.replace('0<=index<10','0<=index<20'),str(core_module),'exec'),ca.__dict__)
    ca.plan_check=lambda root,ac,work=None:check_plan(root,ac,work)
    ca.worker_command=command
    ca.cpu=lambda mode,work,root,pilot,extra=():subprocess.run(
        [sys.executable,__file__,mode,str(work),str(root),str(pilot),str(core_module),*map(str,extra)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True,timeout=7200)
    return ca

def check_plan(root,ac,work=None):
    root=Path(root); p=read(root/'prepared/plan.json')
    require(p['runtime_sha256']==sha(__file__),'runtime binding changed')
    require(p['implementation_hashes']==implementation_hashes(),'implementation binding changed')
    require(p['binding']==ac.scientific_binding(),'scientific binding changed')
    expected=schedule()
    require(p['jobs']==expected,'exact condition x seed inventory or GPU schedule changed')
    cache_names={f'split_cache_n{n}_{suffix}{norm}.npz' for n,suffix in ((17084,'2d861dc4feae'),(2146,'fa2308fb7558'))
                 for norm in ('','_fixed_mv','_dataset_channel_zscore')}
    require(set(p['cache_hashes'])==cache_names,'exact six-cache inventory')
    for n,h in p['controls'].items():require(sha(root/'prepared'/ac.safe(n))==h,'control changed')
    if work is not None:
        for n,h in p['cache_hashes'].items():require(sha(Path(work)/'cache'/ac.safe(n))==h,'cache changed')
        data=read(Path(work)/'data.json')
        require(data['archive_sha256']==ac.ARCHIVE and data['evidence_sha256']==ac.EVIDENCE and data['raw_tree']==ac.RAW_TREE,'dataset binding changed')
    return p

def paired_variant(job, accepted):
    """Reproduce the actual frozen trainer seed/build/load order; no forward pass."""
    import torch
    from src.phase2.model_variants import build_model
    from src.phase2.checkpoint_compat import load_pure_state_dict_secure
    seed=job['seed']; torch.manual_seed(seed);control=build_model(job['matched_control'])
    if job['matched_control'].startswith('ecg_resnet'):
        gap=load_pure_state_dict_secure(Path(accepted)/f'controls/paired_backbone_init_seed{seed}.pt',map_location='cpu')
        control.load_state_dict(gap,strict=False)
    torch.manual_seed(seed if job['model']==job['matched_control'] else seed+10000)
    variant=build_model(job['model']);cs=control.state_dict();vs=variant.state_dict()
    shared={k:v for k,v in cs.items() if k in vs and v.shape==vs[k].shape}
    require(shared and all(k in shared for k in cs if not k.startswith(('pool.','attention.'))),'shared tensor inventory')
    vs.update(shared);variant.load_state_dict(vs,strict=True)
    require(all(torch.equal(variant.state_dict()[k],v) for k,v in shared.items()),'initialization mismatch')
    def digest(state):
        h=hashlib.sha256()
        for k,v in sorted(state.items()):
            a=v.detach().cpu().numpy();h.update(k.encode()+str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
        return h.hexdigest()
    proof=dict(run_id=job['run_id'],shared_keys=sorted(shared),new_keys=sorted(set(vs)-set(shared)),
               control_shared_sha256=digest(shared),variant_shared_sha256=digest({k:vs[k] for k in shared}),
               control_state_sha256=digest(cs),variant_state_sha256=digest(vs),seed=seed,
               control_rng_order='manual_seed(seed), build_model(control), optional accepted GAP load(strict=False)')
    return variant.state_dict(),proof

def schedule():
    proposal=validate_plan(build_plan()); jobs=[]
    for k,j in enumerate(proposal['jobs']):
        c=j['common'];jobs.append({**j,'run_id':j['job_id'],'pair':k//2,
            'gpu':(k%2+k//10)%2,'init':f"controls/{j['job_id']}.pt",
            'perm':f"controls/paired_perms_seed{j['seed']}_n17084_ep20.npy",
            'common':dict(epochs=20,batch_size=16,lr=c['learning_rate'],weight_decay=.0001,
                scheduler='none',norm_mode=j['normalization'],loss_mode=j['loss'],snapshot_epochs='5')})
    return jobs

def command(work,root,pair,j):
    c=j['common'];cmd=[sys.executable,str(Path(work)/'repo/src/phase2/trainer.py'),
        '--model',j['model'],'--out_dir',str(Path(pair)/'runs'/j['run_id']),'--seed',str(j['seed'])]
    for k in ('epochs','batch_size','lr','weight_decay','scheduler','norm_mode','loss_mode','snapshot_epochs'):
        cmd+=['--'+k,str(c[k])]
    return cmd+['--cpu_threads','2','--io_workers','4','--data_dir',read(Path(work)/'data.json')['dataset'],
        '--cache_dir',str(Path(work)/'cache'),'--perm_path',str(Path(root)/'prepared'/j['perm']),
        '--init_weights_path',str(Path(root)/'prepared'/j['init']),'--keep_last_checkpoint']

def prepare(work,root,pilot,core_module,accepted_prepared):
    ca=api(core_module); ac=ca.controller(pilot);ca.bound(work,ac)
    require(not Path(root).exists(),'workspace exists; restore instead of regenerating')
    subprocess.run([sys.executable,__file__,'--prepare',str(work),str(root),str(pilot),str(core_module),str(accepted_prepared)],
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True,timeout=14400)
    return ca.pack(Path(root)/'prepared',Path(root)/'exports','ablation_prepared',ac)

def prepare_cpu(work,root,pilot,core_module,accepted):
    ca=api(core_module);ac=ca.controller(pilot);work=ca.bound(work,ac);root=Path(root)
    require(shutil.disk_usage(work).free/2**30>18,'preparation/export/recovery needs >18 GiB free including 10 GiB reserve')
    sys.path.insert(0,str(work/'repo'))
    import torch,numpy as np
    from src.phase2.checkpoint_compat import atomic_torch_save
    from src.phase2.trainer import build_arg_parser,_load_or_build_datasets
    from ablation_adapter import verify_train_only_weights,verify_permutation
    import pandas as pd
    data=read(work/'data.json');dataset=Path(data['dataset'])
    require(data['archive_sha256']==ac.ARCHIVE and data['evidence_sha256']==ac.EVIDENCE and data['raw_tree']==ac.RAW_TREE,'accepted dataset binding')
    require(sha(dataset/'ptbxl_database.csv')=='7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b','metadata authentication')
    ac.exclusion(pd.read_csv(dataset/'ptbxl_database.csv'),[dataset,Path(data['input_root'])])
    accepted=Path(accepted); parent=read(accepted/'plan.json')
    require(sha(accepted/'plan.json')=='f2b3646291f965b13a1694dc28a599dff687ac92e188586635dc4305ae2d9d3e','accepted core plan identity')
    for n,h in parent['controls'].items():require(sha(accepted/n)==h,'accepted control hash')
    dest=root/'prepared';dest.mkdir(parents=True,exist_ok=False);(dest/'controls').mkdir()
    jobs=schedule(); proofs=[]
    for j in jobs:
        seed=j['seed'];perm=accepted/j['perm'];target=dest/j['perm']
        if not target.exists():
            verify_permutation(perm);shutil.copy2(perm,target)
        state,proof=paired_variant(j,accepted)
        atomic_torch_save(state,dest/j['init'],write_sidecar=True);proofs.append(proof)
        del state
    # Uses the frozen loader's Train-only fixed-mV statistics and cache writer.
    # WORK's authenticated archive root excludes Fold10 physically.
    cache_proofs=[];channel_stats_proof=None
    for norm in ('per_record_zscore','fixed_mv','dataset_channel_zscore'):
        require(shutil.disk_usage(work).free/2**30>14,'cache preparation disk reserve')
        args=build_arg_parser().parse_args(['--model','ecg_resnet_attention','--out_dir',str(root/'unused'),
            '--data_dir',read(work/'data.json')['dataset'],'--cache_dir',str(work/'cache'),'--norm_mode',norm])
        tr,va=_load_or_build_datasets(args)
        require(len(tr)==17084 and len(va)==2146,'cache split counts')
        weights=verify_train_only_weights(Path(__file__).with_name('TRAIN_ONLY_CLASS_WEIGHTS.json'),tr.Y.numpy())
        cache_proofs.append(dict(normalization=norm,weights=weights,train_records=len(tr),val_records=len(va)))
        if norm=='fixed_mv':
            from src.phase2.dataset_compat import _channel_stats_digest
            mean=tr.X.numpy().mean(axis=(0,2)).astype(np.float32);std=tr.X.numpy().std(axis=(0,2)).astype(np.float32)
            channel_stats_proof=dict(source='fixed_mv TRAIN cache only',n_train=len(tr),mean=mean.tolist(),std=std.tolist(),sha256=_channel_stats_digest((mean,std)))
        del tr,va
    # A second loader call must be a strict cache hit, even for alternate norms.
    import src.phase2.dataset_compat as dc
    original_reader=dc.read_wfdb_signal
    def forbid(*a,**k):raise RuntimeError('cache-hit proof attempted waveform read')
    dc.read_wfdb_signal=forbid
    try:
        for norm in ('per_record_zscore','fixed_mv','dataset_channel_zscore'):
            args.norm_mode=norm;tr,va=_load_or_build_datasets(args);del tr,va
    finally:dc.read_wfdb_signal=original_reader
    controls={p.relative_to(dest).as_posix():sha(p) for p in (dest/'controls').iterdir() if p.is_file()}
    caches={p.relative_to(work/'cache').as_posix():sha(p) for p in (work/'cache').rglob('*') if p.is_file()}
    ac.atomic(dest/'plan.json',dict(jobs=jobs,controls=controls,cache_hashes=caches,
        binding=ac.scientific_binding(),runtime_sha256=sha(__file__),implementation_hashes=implementation_hashes(),
        initialization_proofs=proofs,cache_proofs=cache_proofs,channel_stats_proof=channel_stats_proof,cache_hit_waveform_reads=0))

def verify_cpu(work,root,pilot,core_module,index):
    ca=api(core_module);ac=ca.controller(pilot);work=ca.bound(work,ac);plan=check_plan(root,ac,work)
    sys.path.insert(0,str(work/'repo'))
    from src.phase2.trainer import build_arg_parser,_load_or_build_datasets
    import src.phase2.dataset_compat as dc
    def forbid(*a,**k):raise RuntimeError('artifact verification cannot read waveforms')
    dc.read_wfdb_signal=forbid
    from src.phase2.checkpoint_compat import compute_dataset_manifest_digest
    results=[]
    for j in plan['jobs'][index*2:index*2+2]:
        args=build_arg_parser().parse_args(['--model',j['model'],'--out_dir',str(root),
            '--data_dir',read(work/'data.json')['dataset'],'--cache_dir',str(work/'cache'),'--norm_mode',j['normalization']])
        tr,va=_load_or_build_datasets(args)
        ds=compute_dataset_manifest_digest(tr.ecg_ids,tr.Y.numpy(),va.ecg_ids,va.Y.numpy(),j['normalization'])
        results.append(ca.verify_run(Path(root)/'pairs'/f'{index:02d}'/'runs'/j['run_id'],j,plan,root,(va.ecg_ids,va.Y.numpy()),ds))
    target=Path(root)/'pairs'/f'{index:02d}'/'validation.json'
    if target.exists():require(read(target)==results,'existing validation changed')
    else:ac.atomic(target,results)

def diagnostics(work,root,pilot,core_module):
    ca=api(core_module);ca.diagnostics(work,root,pilot)
    ca.controller(pilot).atomic(Path(root)/'variant_diagnostic.json',dict(runtime_sha256=sha(__file__),status='passed'))

def run_pair(work,root,pilot,core_module,index,authorized=False):
    require(authorized is True,'explicit human training authorization required')
    require(read(Path(root)/'variant_diagnostic.json')==dict(runtime_sha256=sha(__file__),status='passed'),'runtime Linux diagnostic required')
    ca=api(core_module);ac=ca.controller(pilot);plan=check_plan(root,ac,work)
    receipt=read(Path(root)/'cache_receipt.json')
    require(receipt['files']=={n:h for n,h in plan['cache_hashes'].items() if n not in ac.CACHES},'alternate caches require independent external recovery')
    require(shutil.disk_usage(work).free/2**30>12.5,'pair artifacts/export need >12.5 GiB free including reserve')
    return ca.run_pair(work,root,pilot,index,accepted=True,authorized=True)

def restore_prepared(work,root,pilot,core_module,archive,digest):
    return api(core_module).restore_prepared(work,root,pilot,archive,digest)

def restore_pair(work,root,pilot,core_module,archive,digest):
    return api(core_module).restore_pair(work,root,pilot,archive,digest)

def mount_pair(work,root,pilot,core_module,archive,digest,extracted_input):
    """Storage-safe fresh recovery: reuse authenticated read-only Kaggle output.

    Only link existing input evidence; unchanged restore_pair still verifies the
    complete registry, configuration, telemetry and every completed artifact.
    """
    require(sys.platform.startswith('linux'),'read-only evidence mounting requires Kaggle Linux')
    ca=api(core_module);ac=ca.controller(pilot);source=Path(extracted_input).resolve()
    require(source.is_relative_to(Path('/kaggle/input')),'evidence must be a private read-only input')
    manifest=authenticated_manifest(archive,digest,ac)
    actual={p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    require(actual==set(manifest)|{'CHECKSUMS.json'},'read-only input inventory')
    require(read(source/'CHECKSUMS.json')==manifest,'input checksum manifest')
    for n,h in manifest.items():require(sha(source/ac.safe(n))==h,'read-only payload changed')
    result=read(source/'result.json');index=result['pair'];reg=ca.verify_registry(root)
    require(result['status']=='success' and index==len(reg) and result['previous_registry']==reg,'mounted predecessor success/order')
    require(result['plan_sha256']==sha(Path(root)/'prepared/plan.json'),'mounted plan binding')
    target=Path(root)/'pairs'/f'{index:02d}';target.parent.mkdir(parents=True,exist_ok=True)
    require(not target.exists(),'no replacement of existing attempts')
    def mounted_unpack(a,d,stage,controller):
        require(Path(a)==Path(archive) and d==digest,'mount authentication changed')
        Path(stage).symlink_to(source,target_is_directory=True)
        target.symlink_to(source,target_is_directory=True)
        return manifest
    ca.unpack=mounted_unpack
    return ca.restore_pair(work,root,pilot,archive,digest)

def export_caches(work,root,pilot,core_module):
    """One-time alternate-cache bundle, never includes original datasets/pilots."""
    ca=api(core_module);ac=ca.controller(pilot);plan=check_plan(root,ac,work)
    names={n:h for n,h in plan['cache_hashes'].items() if n not in ac.CACHES}
    require(len([n for n in names if n.endswith('.npz')])==4,'four alternate train/val caches required')
    exports=Path(root)/'exports';exports.mkdir(exist_ok=True)
    target=exports/('alternate_caches_'+uuid.uuid4().hex+'.bin');temp=target.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_STORED) as z:
        for n in names:z.write(Path(work)/'cache'/ac.safe(n),n)
        z.writestr('CHECKSUMS.json',json.dumps(names,sort_keys=True))
    with zipfile.ZipFile(temp) as z:
        require(z.testzip() is None,'cache export CRC')
        for n,h in names.items():
            with z.open(n) as f:require(hashlib.file_digest(f,'sha256').hexdigest()==h,'cache export hash')
    os.replace(temp,target);digest=sha(target);target.with_suffix('.bin.sha256').write_text(digest+'  '+target.name+'\n')
    return dict(path=str(target),sha256=digest)

def restore_caches(work,root,pilot,core_module,archive,digest):
    ca=api(core_module);ac=ca.controller(pilot);ca.bound(work,ac)
    # Plan authentication is provided by the independently authenticated prepared
    # bundle; this may be restored before caches via stage_prepared below.
    plan=check_plan(root,ac);stage=Path(root)/('cache_restore_'+uuid.uuid4().hex)
    expected={n:h for n,h in plan['cache_hashes'].items() if n not in ac.CACHES}
    manifest=authenticated_manifest(archive,digest,ac)
    require(manifest==expected,'alternate cache inventory/binding')
    if all((Path(work)/'cache'/n).is_file() and sha(Path(work)/'cache'/n)==h for n,h in manifest.items()):
        # Live session: external bytes independently authenticated, all local
        # caches identical. No pointless second 1.8-GiB extraction.
        check_plan(root,ac,work)
        ac.atomic(Path(root)/'cache_receipt.json',dict(sha256=digest,files=manifest));return
    require(shutil.disk_usage(work).free>10*2**30+Path(archive).stat().st_size*2,'cache restore disk budget')
    ca.unpack(archive,digest,stage,ac)
    for n,h in manifest.items():
        dst=Path(work)/'cache'/ac.safe(n)
        require(not dst.exists() or sha(dst)==h,'cache collision')
        if not dst.exists():shutil.copy2(stage/n,dst)
    check_plan(root,ac,work)
    ac.atomic(Path(root)/'cache_receipt.json',dict(sha256=digest,files=manifest))

def stage_prepared(work,root,pilot,core_module,archive,digest):
    """Fresh-session authenticated controls restoration before alternate caches."""
    ca=api(core_module);ac=ca.controller(pilot);ca.bound(work,ac)
    manifest=authenticated_manifest(archive,digest,ac)
    if all((Path(root)/'prepared'/n).is_file() and sha(Path(root)/'prepared'/n)==h for n,h in manifest.items()):
        check_plan(root,ac)
        ac.atomic(Path(root)/'prepared_receipt.json',dict(sha256=digest,plan_sha256=sha(Path(root)/'prepared/plan.json')));return
    require(shutil.disk_usage(work).free>10*2**30+Path(archive).stat().st_size*3,'prepared restore disk budget')
    stage=Path(root)/('prepared_restore_'+uuid.uuid4().hex);manifest=ca.unpack(archive,digest,stage,ac)
    for n,h in manifest.items():
        dst=Path(root)/'prepared'/ac.safe(n)
        require(not dst.exists() or sha(dst)==h,'prepared collision')
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(stage/n,dst)
    check_plan(root,ac)
    ac.atomic(Path(root)/'prepared_receipt.json',dict(sha256=digest,plan_sha256=sha(Path(root)/'prepared/plan.json')))

def authenticated_manifest(archive,digest,ac):
    require(isinstance(digest,str) and len(digest)==64 and set(digest)<=set('0123456789abcdef') and sha(archive)==digest,'external bundle authentication')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist();require(len(names)==len(set(names)),'duplicate archive paths')
        for info in z.infolist():
            ac.safe(info.filename)
            require(not info.is_dir() and stat.S_IFMT(info.external_attr>>16) in (0,stat.S_IFREG),'unsafe archive member')
        manifest=json.loads(z.read('CHECKSUMS.json'))
        require(set(names)==set(manifest)|{'CHECKSUMS.json'},'archive inventory')
        for n,h in manifest.items():
            with z.open(n) as f:require(hashlib.file_digest(f,'sha256').hexdigest()==h,'archive payload checksum')
    return manifest

if __name__=='__main__':
    mode,work,root,pilot,core_module,*rest=sys.argv[1:]
    if mode=='--prepare':prepare_cpu(work,root,pilot,core_module,rest[0])
    elif mode=='--verify':verify_cpu(work,root,pilot,core_module,int(rest[0]))
    else:raise ValueError('unknown CPU mode')
