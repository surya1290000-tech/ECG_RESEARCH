from pathlib import Path,PurePosixPath
import json,hashlib,os,zipfile,stat,uuid,shutil
def require(v,m):
    if not v:raise ValueError(m)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with t.open('xb') as f:f.write(canonical(v));f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def safe(n):
    p=PurePosixPath(n);require(bool(n) and not p.is_absolute() and '..' not in p.parts and ':' not in n and '\\' not in n,'unsafe path');return p
def guard(auth,operation,root=None):
    require(auth.get('training') is False,'training must stay disabled')
    require(auth.get(operation) is True,'explicit '+operation+' authorization required')
    if operation=='fold10':require(auth.get('inference') is True,'inference authorization required')
    if root is not None:require('kaggle' not in str(Path(root).resolve()).lower(),'test evaluation forbidden in Kaggle workspace')
def package(source,out):
    source=Path(source);out=Path(out);require(not out.exists() and not out.resolve().is_relative_to(source.resolve()),'export collision/recursive bundle')
    files={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file() and not p.name.endswith('.tmp')}
    require(files and 'CHECKSUMS.json' not in files,'invalid export source')
    out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(source/n,n)
        z.writestr('CHECKSUMS.json',canonical(files))
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None,'archive CRC')
        for n,h in files.items():require(hashlib.sha256(z.read(n)).hexdigest()==h,'export hash')
    os.replace(tmp,out);h=sha(out);out.with_suffix(out.suffix+'.sha256').write_text(h+'  '+out.name+'\n');return dict(path=str(out),sha256=h)
def restore(archive,trusted,dest):
    require(len(trusted)==64 and sha(archive)==trusted,'independent external hash mismatch')
    dest=Path(dest);require(not dest.exists(),'restore destination exists')
    stage=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist();require(len(names)==len(set(names)),'duplicate paths')
        for i in z.infolist():safe(i.filename);require(not i.is_dir() and stat.S_IFMT(i.external_attr>>16) in (0,stat.S_IFREG),'unsafe member')
        m=json.loads(z.read('CHECKSUMS.json'));require(set(names)==set(m)|{'CHECKSUMS.json'},'archive inventory')
        for n,h in m.items():require(hashlib.sha256(z.read(n)).hexdigest()==h,'archive payload')
        stage.mkdir(parents=True);z.extractall(stage)
    stage.rename(dest);return m

def recover_attempt(archive,trusted,dest,protocol_sha):
    """Restore failures for audit; only verified success may be reused."""
    restore(archive,trusted,dest);dest=Path(dest)
    execution=json.loads((dest/'execution.json').read_text())
    result_path=dest/'payload/result.json'
    reusable=False
    if execution['status']=='success' and execution['cleanup_verified'] and result_path.is_file():
        result=json.loads(result_path.read_text())
        require(result['protocol_sha256']==protocol_sha,'restored scientific binding')
        for n,h in result['files'].items():safe(n);require(sha(dest/'payload'/n)==h,'restored artifact hash')
        reusable=result['status']=='success'
    return dict(status='verified_success' if reusable else 'failure_evidence_audit_only',reusable=reusable,retry_authorized=False,bundle_sha256=trusted)
