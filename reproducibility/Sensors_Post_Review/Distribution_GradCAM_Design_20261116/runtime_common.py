from pathlib import Path
import os, json, hashlib, shutil, time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
POST = ROOT.parent
SUITE = POST / 'All15_Experiments_20261115'
DATA = POST / 'R1_Comment1_All15_Data_20261115'
for key, sub in [('MPLCONFIGDIR','mpl'),('XDG_CACHE_HOME','xdg'),('KERAS_HOME','keras')]:
    os.environ[key] = str(ROOT / '.cache' / sub)
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','4')
LABELS=['normal','overwatered','underwatered']
NAMES=['Cylindrical snake plant','Cactus','ZZ plant','Parlour palm','Dwarf umbrella tree',
       'Moth orchid','Peace lily','Boston fern','Monstera','Water hyacinth','Olive',
       'Orange jasmine','Lady palm','Bengal fig','Dumb cane']

def rows(p):
    with Path(p).open() as f:return [json.loads(x) for x in f if x.strip()]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.tmp')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(p)

def save_rows(p,rr):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rr));tmp.replace(p)

def status(stage,**kwargs):
    row={'stage':stage,'utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),**kwargs}
    save(ROOT/'execution'/f'{stage}_status.json',row)
    print(json.dumps(row,ensure_ascii=False),flush=True)

def guard():
    if (ROOT/'pause.request').exists():
        raise SystemExit(75)
    override=ROOT/'execution/resource_policy_amendment.json'
    reserve=json.loads(override.read_text())['minimum_free_bytes'] if override.exists() else 2*1024**3
    if shutil.disk_usage(ROOT).free<reserve:raise RuntimeError(f'Below execution free-space reserve: {reserve} bytes')
    total=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if total>512*1024**2:raise RuntimeError('Above frozen 512 MiB artifact/cache limit')

def verify_design():
    inv=json.loads((ROOT/'inventory.json').read_text())
    for p,h in inv['input_hashes'].items():assert sha(p)==h,p
    v=json.loads((ROOT/'verification.json').read_text())
    for name in ['analysis_plan.md','analysis_config.json','cam_sample_manifest.jsonl','mask_sample_manifest.jsonl']:
        assert sha(ROOT/name)==v['artifact_hashes'][name],name
    return inv

def configure_tf():
    import setuptools
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(20261116)
    return tf
