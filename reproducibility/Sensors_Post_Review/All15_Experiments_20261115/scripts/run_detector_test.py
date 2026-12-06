"""Evaluate all 15 original leaf detectors with explicit independence strata."""
from shared import *
import fcntl, sys, gc
os.environ['YOLO_CONFIG_DIR']=str(ROOT/'.cache/ultralytics')
os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(ROOT/'.cache/xdg')
os.environ['YOLO_VERBOSE']='False'
for key in ['YOLO_CONFIG_DIR','MPLCONFIGDIR','XDG_CACHE_HOME']:Path(os.environ[key]).mkdir(parents=True,exist_ok=True)
from detector_stream import *
from ultralytics import YOLO
import ultralytics

STAGE='04_leaf_detector_test';OUT=ROOT/STAGE

def freeze():
    p=json.loads((OUT/'protocol.json').read_text());assert sha(OUT/'manifest.jsonl')==p['manifest_sha256']
    qa=json.loads((OUT/'harness_verification.json').read_text())
    assert qa['passed'] and qa['stream_sha256']==sha(ROOT/'scripts/detector_stream.py')
    headers=json.loads((OUT/'header_verification.json').read_text())
    assert headers['passed'] and headers['manifest_sha256']==p['manifest_sha256']
    assert headers['header_audit_sha256']==sha(OUT/'image_header_audit.jsonl')
    evidence={'protocol_sha256':sha(OUT/'protocol.json'),'manifest_sha256':p['manifest_sha256'],
              'scripts':{name:sha(ROOT/'scripts'/name) for name in ['run_detector_test.py','detector_stream.py']},
              'libraries':{'ultralytics':ultralytics.__version__,'torch':torch.__version__,'numpy':np.__version__,'opencv':cv2.__version__},
              'ultralytics_validator_sha256':sha(Path(ultralytics.__file__).parent/'models/yolo/detect/val.py'),
              'ultralytics_metrics_sha256':sha(Path(ultralytics.__file__).parent/'utils/metrics.py'),
              'harness_verification_sha256':sha(OUT/'harness_verification.json'),
              'header_verification_sha256':sha(OUT/'header_verification.json')}
    lock=OUT/'run_lock.json'
    if lock.exists():assert json.loads(lock.read_text())['evidence']==evidence,'Frozen implementation/input mismatch'
    else:write(lock,{'frozen_utc':stamp(),'evidence':evidence})
    return p,evidence

def aggregate(per_species):
    result={}
    for label,status in [('verified_outside_TS','outside_entire_TS_source_pool'),('historical_split_unknown','historical_split_membership_unknown')]:
        rows=[v for v in per_species.values() if v['independence']==status]
        ap=[r['metrics']['AP_confidence_floor_0_001'] for r in rows]
        counts={k:sum(r['metrics']['fixed_confidence_0_25'][k] for r in rows) for k in ['true_positive','false_positive','false_negative','images_without_detection','images','ground_truth_boxes','predictions']}
        tp=counts['true_positive'];p=tp/max(1,tp+counts['false_positive']);r=tp/max(1,tp+counts['false_negative'])
        counts.update(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0)
        result[label]={'species_count':len(rows),'species_macro_AP50':float(np.mean([r['metrics/mAP50(B)'] for r in ap])),
                       'species_macro_AP50_95':float(np.mean([r['metrics/mAP50-95(B)'] for r in ap])),
                       'fixed_confidence_0_25_pooled_counts':counts}
    return result

def main():
    OUT.mkdir(exist_ok=True);guard=(OUT/'process.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    install_pause_signal();check_pause(STAGE);check_space();torch.set_num_threads(4)
    protocol,evidence=freeze();manifest=read_rows(OUT/'manifest.jsonl');summaries={}
    for code in CODES:
        check_pause(STAGE,next_species=code);info=protocol['species'][code];modelinfo=info['model'];modelpath=Path(modelinfo['path'])
        assert sha(modelpath)==modelinfo['sha256'];rows=[r for r in manifest if r['species_code']==code]
        folder=OUT/'species'/code;folder.mkdir(parents=True,exist_ok=True)
        completed=folder/'completed.json'
        if completed.exists():
            done=json.loads(completed.read_text());assert done['run_lock_sha256']==sha(OUT/'run_lock.json')
            assert done['summary_sha256']==sha(folder/'summary.json');summaries[code]=json.loads((folder/'summary.json').read_text());continue
        missing=[]
        for r in rows:
            path=folder/'records'/(r['source_id']+'.json.gz')
            if not path.exists():missing.append(r);continue
            rec=read_record(path)
            assert rec['source_id']==r['source_id'] and rec['label_sha256']==r['label_sha256']
            assert rec['model_sha256']==modelinfo['sha256'] and rec['manifest_sha256']==protocol['manifest_sha256']
        print('DETECTOR_START',code,info['plant_name'],'new',len(missing),'total',len(rows),flush=True)
        if missing:
            # Paths exist for the library's YAML schema checks; actual test photos stream from the frozen ZIP manifest.
            yaml=folder/'data.yaml';yaml.write_text('path: '+json.dumps(str(folder))+'\ntrain: .\nval: .\ntest: .\nnames:\n  0: leaf\n')
            model=YOLO(str(modelpath));params=dict(protocol['inference']);params['imgsz']=modelinfo['imgsz']
            validator=validator_type(missing,modelinfo['imgsz'],folder,modelinfo['sha256'],protocol['manifest_sha256'])
            metrics=model.val(validator=validator,data=str(yaml),plots=False,save_json=False,save_txt=False,
                              project=str(folder),name='library_run',exist_ok=True,verbose=False,workers=0,**params)
            write(folder/'last_library_pass.json',{'n_new_images':len(missing),'metrics':{k:float(v) for k,v in metrics.results_dict.items()},'utc':stamp()})
            del model,metrics;gc.collect()
        records=[read_record(folder/'records'/(r['source_id']+'.json.gz')) for r in rows]
        values=replay_metrics(records,folder)
        if len(missing)==len(rows):
            actual=json.loads((folder/'last_library_pass.json').read_text())['metrics']
            for k,v in actual.items():assert math.isclose(v,values['AP_confidence_floor_0_001'][k],abs_tol=1e-10),k
        summary={'species_code':code,'plant_name':info['plant_name'],'independence':info['independence'],
                 'setup_groups':info['selected_groups'],'model':modelinfo,'metrics':values}
        write(folder/'summary.json',summary)
        write(completed,{'utc':stamp(),'run_lock_sha256':sha(OUT/'run_lock.json'),'summary_sha256':sha(folder/'summary.json'),
                         'n_records':len(records),'all_saved_matching_results_recomputed':True})
        summaries[code]=summary;print('DETECTOR_COMPLETE',code,values['AP_confidence_floor_0_001'],flush=True)
    summary={'completed_utc':stamp(),'species_count':len(summaries),'image_count':sum(s['metrics']['images'] for s in summaries.values()),
             'per_species':summaries,'separate_aggregates':aggregate(summaries),
             'independence_limitation':'The 03/13/15 results are descriptive only because the original train/validation/test membership is unavailable. They do not establish an independent test of those three original detectors.',
             'annotation_limitation':protocol['annotation_scope'],'protocol_sha256':sha(OUT/'protocol.json')}
    write(OUT/'summary.json',summary)
    write(OUT/'verification.json',{'passed':True,'utc':stamp(),'summary_sha256':sha(OUT/'summary.json'),
        'all_15_fixed_models_evaluated':True,'test_independence_verified_for_all_15':False,
        'test_independence_verified_species_count':12,'unverified_species_count':3,
        'saved_TP_arrays_recomputed_with_library_matching':True,'no_detection_images_retained':True,
        'scope':'Completed performance computation for all 15, with independence limitations preserved; not closure of independent testing for 03/13/15.'})
    progress(STAGE,'complete_with_independence_limitations',completed_species=15,verified_independent_species=12,descriptive_only_species=3)
    # Also supports the already-running initial controller, which predated the report hook.
    from write_suite_report import main as write_report
    write_report()

if __name__=='__main__':main()
