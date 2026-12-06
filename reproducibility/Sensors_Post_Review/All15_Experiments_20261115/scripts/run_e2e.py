"""Append the nine new species to the unchanged six-species integration audit."""
from shared import *
import sys, time, zipfile, importlib.util, fcntl, gc
sys.path.insert(0,str(OLD_E2E))
spec=importlib.util.spec_from_file_location('legacy_e2e',OLD_E2E/'run_e2e.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
from scheduling_reference import calendar_scenarios,recommend

STAGE='01_e2e';OUT=ROOT/STAGE

def process(source,pipe,archives):
    t0=time.monotonic()
    r={k:source[k] for k in ['source_id','group','species_code','treatment_code','place','date','view']}
    r.update(true_species=source['plant_name'],true_state=source['label'],identification=None,
             diagnosis=None,oracle_species_diagnosis=None,status='not_processed',errors=[],calendar=[])
    frame=None
    try:
        path=source['image_archive']
        if path not in archives: archives[path]=zipfile.ZipFile(path)
        info=archives[path].getinfo(source['image_member'])
        assert info.CRC==source['source_zip_crc'] and info.file_size==source['source_bytes']
        raw=archives[path].read(info)
        r['source_sha256']=hashlib.sha256(raw).hexdigest()
        frame=pipe.cv2.imdecode(pipe.np.frombuffer(raw,pipe.np.uint8),pipe.cv2.IMREAD_COLOR)
        if frame is None: raise ValueError('Original image could not be decoded')
        r['original_shape']=list(frame.shape)
    except Exception as exc:
        r['status']='decode_error';r['errors'].append(f'decode: {type(exc).__name__}: {exc}')
    if frame is not None:
        try:
            ident=pipe.identify(frame);r['identification']=ident
            if not ident['accepted']: r['status']='rejected'
            else:
                diag=pipe.diagnose(frame,ident['species']);r['diagnosis']=diag
                r['status']='complete' if diag['state'] is not None else 'no_leaf'
        except Exception as exc:
            r['status']='pipeline_error';r['errors'].append(f'pipeline: {type(exc).__name__}: {exc}')
        try:
            if r['diagnosis'] is not None and r['diagnosis']['route_species']==source['plant_name']:
                r['oracle_species_diagnosis']=r['diagnosis']
            else: r['oracle_species_diagnosis']=pipe.diagnose(frame,source['plant_name'])
        except Exception as exc: r['errors'].append(f'oracle: {type(exc).__name__}: {exc}')
    for s in calendar_scenarios(source['plant_name'],source['date']):
        ref=recommend(source['plant_name'],source['label'],s['capture_date'],s['last_watering_date'])
        pred=None
        if r['status']=='complete':
            pred=recommend(r['identification']['species'],r['diagnosis']['state'],s['capture_date'],s['last_watering_date'])
        r['calendar'].append({**s,'reference':ref,'prediction':pred})
    r['elapsed_seconds_including_oracle']=time.monotonic()-t0
    return r

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'process.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    install_pause_signal();check_space()
    p=json.loads((DATA/'e2e/protocol.json').read_text())
    oldp=json.loads((OLD_E2E/'protocol.json').read_text())
    audit=json.loads((OLD_E2E/'evidence/runtime_asset_audit.json').read_text())
    legacy.validate_assets(oldp,audit)
    for key in ['model_asset_audit_sha256','species_order','state_order','plant_detector','species_classifier','leaf_detector','moisture_classifier','calendar','parameters','weights_exact','rule_source_hashes','implementation_differences_from_repository']:
        assert p[key]==oldp[key],key
    assert sha(DATA/'e2e/evaluation_manifest.jsonl')==p['manifest_sha256']
    rows=read_rows(DATA/'e2e/evaluation_manifest.jsonl');assert len(rows)==1572
    oldrun=OLD_E2E/'results/integration_20261112T145431_704738Z'
    oldmeta=json.loads((oldrun/'metadata.json').read_text())
    assert oldmeta['complete'] and sha(oldrun/'predictions.jsonl')==oldmeta['predictions_sha256']
    oldmanifest={r['source_id']:r for r in read_rows(OLD_E2E/'evaluation_manifest.jsonl')}
    oldresults={r['source_id']:r for r in read_rows(oldrun/'predictions.jsonl')}
    assert len(oldresults)==685
    record_dir=OUT/'records';record_dir.mkdir(exist_ok=True)
    freeze={'created_utc':stamp(),'data_manifest_sha256':p['manifest_sha256'],
            'legacy_run_script_sha256':sha(OLD_E2E/'run_e2e.py'),
            'wrapper_sha256':sha(__file__),'old_predictions_sha256':oldmeta['predictions_sha256'],
            'n_old':685,'n_new':887,'n_total':1572,'protocol_sha256':sha(DATA/'e2e/protocol.json')}
    frozen=OUT/'run_lock.json'
    if frozen.exists():
        prev=json.loads(frozen.read_text())
        for k in freeze:
            if k!='created_utc': assert prev[k]==freeze[k],k
    else: write(frozen,freeze)
    write(OUT/'protocol.json',p)
    for s in rows:
        if s['source_id'] not in oldresults: continue
        old=oldmanifest[s['source_id']]
        for key in ['image_archive','image_member','source_zip_crc','source_bytes','label','species_code','group']:
            assert old[key]==s[key],(s['source_id'],key)
        path=record_dir/(s['source_id']+'.json')
        if not path.exists(): write(path,oldresults[s['source_id']])
        else: assert json.loads(path.read_text())==oldresults[s['source_id']]
    write(OUT/'metadata.json',{'started_utc':freeze['created_utc'],'complete':False,
        'protocol_sha256':sha(OUT/'protocol.json'),'manifest_sha256':p['manifest_sha256'],
        'training_performed':False,'threshold_retuned':False,'complete_unseen_group_independence':False,
        'synthetic_calendar_inputs':True,'reuse':{'n':685,'source':str(oldrun)},'packages':audit['packages']})
    todo=[s for s in rows if not (record_dir/(s['source_id']+'.json')).exists()]
    progress(STAGE,'running',completed=len(rows)-len(todo),total=len(rows),remaining=len(todo))
    check_pause(STAGE,completed=len(rows)-len(todo),total=len(rows))
    pipe=legacy.Pipeline(p,audit) if todo else None
    archives={};last_species=None;started=time.monotonic()
    for i,s in enumerate(todo):
        check_pause(STAGE,completed=len(rows)-len(todo)+i,total=len(rows))
        if i%10==0: check_space()
        if s['species_code']!=last_species:
            pipe.models={k:v for k,v in pipe.models.items() if k=='plant_identifier'}
            pipe.detectors={k:v for k,v in pipe.detectors.items() if k=='whole_plant'}
            gc.collect();last_species=s['species_code']
        r=process(s,pipe,archives)
        # Infrastructure failures are not silently turned into scientific results.
        if r['errors']:
            write(OUT/'infrastructure_failure.json',r)
            raise RuntimeError('Execution error; retained for repair without counting as a model outcome: '+repr(r['errors']))
        write(record_dir/(s['source_id']+'.json'),r)
        n=len(rows)-len(todo)+i+1
        pr=progress(STAGE,'running',completed=n,total=len(rows),new_completed=i+1,new_total=len(todo),
                    species=s['plant_name'],last_source=s['source_id'],elapsed_seconds=time.monotonic()-started)
        if (i+1)%10==0 or i==len(todo)-1: print(json.dumps(pr,ensure_ascii=False),flush=True)
    for a in archives.values():a.close()
    records=[json.loads((record_dir/(s['source_id']+'.json')).read_text()) for s in rows]
    assert len({r['source_id'] for r in records})==1572
    with (OUT/'predictions.jsonl.tmp').open('w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    (OUT/'predictions.jsonl.tmp').replace(OUT/'predictions.jsonl')
    meta=json.loads((OUT/'metadata.json').read_text())
    meta.update(complete=True,finished_utc=stamp(),predictions_sha256=sha(OUT/'predictions.jsonl'),n_records=len(records))
    write(OUT/'metadata.json',meta)
    import summarize_e2e as summ
    summ.BASE=DATA/'e2e';sys.argv=['summarize_e2e.py',str(OUT)]
    summ.main()
    assert json.loads((OUT/'verification.json').read_text())['passed']
    progress(STAGE,'complete',completed=1572,total=1572,summary_path=str(OUT/'summary.json'))

if __name__=='__main__': main()
