"""Lock the predefined random control, then fit all 12 models before testing."""
from common import ROOT, CODES, LABELS, sha_file, write_json, read_jsonl, stamp
from collections import Counter
from pathlib import Path
import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time

ap=argparse.ArgumentParser()
ap.add_argument('--cpu',action='store_true')
args=ap.parse_args()
protocol=json.loads((ROOT/'protocol.json').read_text())
reference=Path(protocol['reference_root'])
reference_lock=json.loads((reference/'run_lock.json').read_text())
assert sha_file(ROOT/'scripts/common.py')==reference_lock['implementation_sha256']['common.py']
assert sha_file(reference/'results/summary.json')==protocol['reference_summary_sha256']
assert sha_file(ROOT/'manifests/prepared_sources.jsonl')==protocol['source_manifest_sha256']
assert sha_file(ROOT/'manifests/crops.jsonl')==protocol['crop_manifest_sha256']
assert sha_file(ROOT/'manifests/assignments.jsonl')==protocol['assignment_sha256']
assert sha_file(ROOT/'scripts/prepare_control.py')==protocol['prepare_script_sha256']
assert sha_file(ROOT/'.cache/keras/models/weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5')==protocol['imagenet_weights_sha256']
counts=json.loads((ROOT/'manifests/matched_counts.json').read_text())
assert counts['all_count_checks_passed'] and len(counts['folds'])==12
packages=sorted((d.metadata['Name'],d.version) for d in importlib.metadata.distributions())
package_text='\n'.join(n+'=='+v for n,v in packages)+'\n'
assert package_text==(reference/'evidence/runtime_packages.txt').read_text(), 'Runtime differs from reference experiment'
(ROOT/'evidence/runtime_packages.txt').write_text(package_text)
scripts=['common.py','prepare_control.py','train_fold.py','run_training.py','evaluate_all.py']
lock_path=ROOT/'run_lock.json'
if lock_path.exists():
    lock=json.loads(lock_path.read_text())
    assert lock['force_cpu']==args.cpu
    assert lock['protocol_sha256']==sha_file(ROOT/'protocol.json')
    for name,digest in lock['implementation_sha256'].items():
        assert sha_file(ROOT/'scripts'/name)==digest,name
else:
    lock={
        'locked_at_utc':stamp(),'status':'Locked before any control model fitting or test inference',
        'force_cpu':args.cpu,'seed':42,'split_seed':protocol['split_seed'],'class_order':LABELS,
        'protocol_sha256':sha_file(ROOT/'protocol.json'),
        'source_manifest_sha256':protocol['source_manifest_sha256'],
        'crop_manifest_sha256':protocol['crop_manifest_sha256'],
        'assignment_sha256':protocol['assignment_sha256'],
        'implementation_sha256':{n:sha_file(ROOT/'scripts'/n) for n in scripts},
        'reference_run_lock_sha256':sha_file(reference/'run_lock.json'),
        'same_common_training_implementation_as_reference':True,
        'same_runtime_packages_as_reference':True,
        'runtime_validation':'Same unchanged virtual environment and common recipe as completed LOEO; GPU presence and model save/reload parity asserted during every fit.',
        'all_fits_before_test_inference':True,
        'confidence_interval_plan':protocol['uncertainty']}
    write_json(lock_path,lock)
started=time.monotonic()
completed=[]
for code in CODES:
    for fold in ['A_to_B','B_to_A']:
        name=code+'_'+fold
        done=ROOT/'models'/name/'completed.json'
        if done.exists():
            d=json.loads(done.read_text())
            assert d['model_sha256']==sha_file(done.parent/'final.keras')
            assert d['run_lock_sha256']==sha_file(lock_path)
            completed.append(name)
            continue
        status={'updated_at_utc':stamp(),'state':'training','current_fold':name,
                'completed_folds':completed,'total_folds':12,'pid':os.getpid(),
                'elapsed_seconds_this_invocation':time.monotonic()-started,'held_out_results_computed':False}
        write_json(ROOT/'logs/run_progress.json',status)
        cmd=[sys.executable,'-u',str(ROOT/'scripts/train_fold.py'),'--species',code,'--fold',fold]
        if args.cpu:cmd.append('--cpu')
        print('STARTING_FOLD',name,stamp(),flush=True)
        with (ROOT/'logs'/(name+'_training.log')).open('a') as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
        if result.returncode:
            status.update(state='failed',exit_code=result.returncode,updated_at_utc=stamp())
            write_json(ROOT/'logs/run_progress.json',status)
            raise RuntimeError('Training failed: '+name)
        assert done.exists()
        completed.append(name)
        print('FINISHED_FOLD',name,stamp(),flush=True)
write_json(ROOT/'logs/run_progress.json',{
    'updated_at_utc':stamp(),'state':'all_training_complete','completed_folds':completed,
    'total_folds':12,'held_out_results_computed':False,'elapsed_seconds_this_invocation':time.monotonic()-started})
print('ALL_TRAINING_COMPLETE',stamp(),flush=True)
