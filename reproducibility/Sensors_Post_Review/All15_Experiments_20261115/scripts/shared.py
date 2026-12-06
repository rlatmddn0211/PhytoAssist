"""Persistent experiment control; no dataset copies and no hidden resumption."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, signal

ROOT = Path(__file__).resolve().parents[1]
POST = ROOT.parent
DATA = POST / 'R1_Comment1_All15_Data_20261115'
OLD_E2E = POST / 'R1_Comment3_E2E_20261112'
OLD_LOEO = POST / 'R1_Comment1_SixClass_LOEO_20261112'
OLD_RANDOM = POST / 'R1_Comment1_SixClass_RandomControl_20261112'
OLD_CODES = ['03','08','10','13','14','15']
NEW_CODES = ['01','02','04','05','06','07','09','11','12']
CODES = [f'{i:02d}' for i in range(1,16)]
LABELS = ['normal','overwatered','underwatered']
PAUSE = ROOT / 'pause.request'

def stamp():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read_rows(path):
    with Path(path).open() as f: return [json.loads(l) for l in f if l.strip()]

def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def progress(stage, state, **kwargs):
    row=dict(updated_utc=stamp(),stage=stage,state=state,pid=os.getpid(),**kwargs)
    write(ROOT/stage/'progress.json',row)
    write(ROOT/'current_progress.json',row)
    return row

def check_pause(stage, **kwargs):
    if PAUSE.exists():
        progress(stage,'paused',**kwargs)
        print('PAUSED',stage,flush=True)
        raise SystemExit(75)

def check_space(min_gib=0.75):
    free=shutil.disk_usage(ROOT).free
    if free < min_gib*1024**3:
        raise RuntimeError(f'Insufficient free disk: {free/1024**3:.2f} GiB; required reserve {min_gib} GiB')

def install_pause_signal():
    def handler(signum,frame):
        PAUSE.write_text('Pause requested by process signal at '+stamp()+'\n')
    signal.signal(signal.SIGUSR1,handler)
