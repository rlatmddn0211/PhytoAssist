"""Lock implementation and fit all 12 folds serially, without outer test inference."""
from common import ROOT, CODES, LABELS, sha_file, write_json, read_jsonl, stamp
import argparse
from collections import Counter, defaultdict
import importlib.metadata
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--cpu', action='store_true')
args = ap.parse_args()
summary = json.loads((ROOT / 'manifests/preparation_summary.json').read_text())
protocol = json.loads((ROOT / 'protocol.json').read_text())
assert sha_file(ROOT / 'manifests/selected_sources.jsonl') == protocol['source_manifest_sha256']
assert sha_file(ROOT / 'manifests/crops.jsonl') == summary['crop_manifest_sha256']
rows = read_jsonl(ROOT / 'manifests/crops.jsonl')
sources = read_jsonl(ROOT / 'manifests/prepared_sources.jsonl')
assert len({r['source_id'] for r in sources}) == len(sources) == protocol['selected_source_images']
assert len({r['crop_id'] for r in rows}) == len(rows)
# A duplicate payload across the held-out environment would invalidate this split.
for key in ['image_sha256']:
    seen = defaultdict(list)
    for r in sources:
        if r.get(key): seen[r[key]].append(r)
    conflicts = [v for v in seen.values() if len({(r['species_code'], r['place']) for r in v}) > 1]
    assert not conflicts, ('cross-environment duplicate source image', conflicts[:3])
by_pixel = defaultdict(list)
for r in rows:
    by_pixel[r['input_pixels_sha256']].append(r)
conflicts = [v for v in by_pixel.values() if len({(r['species_code'], r['place']) for r in v}) > 1]
assert not conflicts, ('cross-environment identical prepared crops', conflicts[:3])
probe_path = ROOT / 'evidence' / ('runtime_probe_cpu.json' if args.cpu else 'runtime_probe.json')
probe = json.loads(probe_path.read_text())
assert probe['probe_passed']
fit_smoke = json.loads((ROOT / 'evidence/runtime_fit_smoke.json').read_text())
assert fit_smoke['fit_generator_and_save_reload_smoke_passed']
scripts = ['common.py', 'train_fold.py', 'run_training.py', 'evaluate_all.py']
lock_path = ROOT / 'run_lock.json'
if lock_path.exists():
    lock = json.loads(lock_path.read_text())
    assert lock['force_cpu'] == args.cpu
    for file, digest in lock['implementation_sha256'].items():
        assert sha_file(ROOT / 'scripts' / file) == digest, file
else:
    lock = {
        'locked_at_utc': stamp(), 'status': 'Locked before first fit and any held-out inference',
        'force_cpu': args.cpu, 'seed': 42, 'class_order': LABELS,
        'protocol_sha256': sha_file(ROOT / 'protocol.json'),
        'source_manifest_sha256': protocol['source_manifest_sha256'],
        'crop_manifest_sha256': summary['crop_manifest_sha256'],
        'implementation_sha256': {f: sha_file(ROOT / 'scripts' / f) for f in scripts},
        'runtime_probe_sha256': sha_file(probe_path),
        'runtime_fit_smoke_sha256': sha_file(ROOT / 'evidence/runtime_fit_smoke.json'),
        'all_fits_before_test_inference': True,
        'runtime_note': 'Apple Silicon runtime differs from the original Colab environment; recovered model architecture, pixel preprocessing, augmentation, batch size, optimizer schedule and validation callbacks are retained.',
        'exact_source_or_prepared_input_duplicate_across_environments': 0,
        'confidence_interval_plan': 'Descriptive conditional-on-fitted-model bootstrap of whole test setup groups, stratified by species and treatment (two groups per stratum), 5000 draws, seed 20261112; no independent-leaf binomial intervals. The very small number of pots/environments limits population inference.'}
    write_json(lock_path, lock)
    packages = sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions())
    (ROOT / 'evidence/runtime_packages.txt').write_text('\n'.join(n+'=='+v for n,v in packages)+'\n')
started = time.monotonic()
completed = []
for code in CODES:
    for fold in ['L_to_B', 'B_to_L']:
        name = code + '_' + fold
        done = ROOT / 'models' / name / 'completed.json'
        if done.exists():
            d = json.loads(done.read_text())
            assert d['model_sha256'] == sha_file(done.parent / 'final.keras')
            assert d['run_lock_sha256'] == sha_file(lock_path)
            completed.append(name)
            continue
        status = {'updated_at_utc': stamp(), 'state': 'training',
                  'current_fold': name, 'completed_folds': completed, 'total_folds': 12,
                  'pid': os.getpid(), 'elapsed_seconds_this_invocation': time.monotonic() - started,
                  'held_out_results_computed': False}
        write_json(ROOT / 'logs/run_progress.json', status)
        cmd = [sys.executable, '-u', str(ROOT / 'scripts/train_fold.py'),
               '--species', code, '--fold', fold] + (['--cpu'] if args.cpu else [])
        print('STARTING_FOLD', name, stamp(), flush=True)
        with (ROOT / 'logs' / (name + '_training.log')).open('a') as log:
            process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if process.returncode:
            status.update(state='failed', exit_code=process.returncode, updated_at_utc=stamp())
            write_json(ROOT / 'logs/run_progress.json', status)
            raise SystemExit('Training failed; see '+str(ROOT/'logs'/(name+'_training.log')))
        assert done.exists()
        completed.append(name)
        print('FINISHED_FOLD', name, stamp(), flush=True)
write_json(ROOT / 'logs/run_progress.json', {
    'updated_at_utc': stamp(), 'state': 'all_training_complete',
    'completed_folds': completed, 'total_folds': 12,
    'held_out_results_computed': False, 'elapsed_seconds_this_invocation': time.monotonic()-started})
print('ALL_TRAINING_COMPLETE', stamp(), flush=True)
