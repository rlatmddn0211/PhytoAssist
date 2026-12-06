"""Freeze a source-image-random control with exact per-label sample counts.

No image is re-extracted, no prior PhytoAssist weights are used, and the
completed environment-held-out experiment is never modified.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
from common import ROOT, CODES, LABELS, stamp, sha_file, write_json, read_jsonl

REFERENCE = ROOT.parent / 'R1_Comment1_SixClass_LOEO_20261112'
SEED = 20261112
SLOTS = [(part, role) for part in ['A', 'B'] for role in ['train', 'validation', 'reserve']]
PART = {'L': 'A', 'B': 'B'}
ROLE = {'train': 'train', 'validation': 'validation', 'gap': 'reserve'}

def dump(path, rows):
    with path.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')

def signature(rows, part_key, role_key):
    return Counter((r['species_code'], r[part_key], r[role_key], r['label'], r['valid_crop_count'])
                   for r in rows)

def main():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('Frozen control already exists; do not resample after outcomes.')
    for sub in ['manifests', 'models', 'results', 'logs', 'evidence', '.cache/keras/models']:
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    ref_lock = json.loads((REFERENCE / 'run_lock.json').read_text())
    ref_verification = json.loads((REFERENCE / 'results/verification.json').read_text())
    assert ref_verification['status'] == 'passed'
    assert sha_file(REFERENCE / 'results/summary.json') == ref_verification['summary_sha256']
    assert sha_file(REFERENCE / 'manifests/crops.jsonl') == ref_lock['crop_manifest_sha256']
    original_sources = read_jsonl(REFERENCE / 'manifests/prepared_sources.jsonl')
    original_crops = read_jsonl(REFERENCE / 'manifests/crops.jsonl')
    assert len(original_sources) == 10706 and len(original_crops) == 21380
    strata = defaultdict(list)
    target = Counter()
    for r in original_sources:
        key = (r['species_code'], r['label'], r['valid_crop_count'])
        strata[key].append(r)
        target[key + (PART[r['place']], ROLE[r['development_role']])] += 1
    rng = np.random.default_rng(SEED)
    assignment = {}
    for key, rows in sorted(strata.items()):
        rows = sorted(rows, key=lambda r: r['source_id'])
        shuffled = [rows[i] for i in rng.permutation(len(rows))]
        start = 0
        for partition, role in SLOTS:
            n = target[key + (partition, role)]
            for r in shuffled[start:start+n]:
                assignment[r['source_id']] = {'control_partition': partition, 'control_role': role}
            start += n
        assert start == len(rows)
    sources = [{**r, **assignment[r['source_id']]} for r in original_sources]
    crops = [{**r, **assignment[r['source_id']]} for r in original_crops]
    sources.sort(key=lambda r: r['source_id'])
    crops.sort(key=lambda r: r['crop_id'])
    assert len(assignment) == len(sources)
    translated = [{**r, 'control_partition': PART[r['place']], 'control_role': ROLE[r['development_role']]}
                  for r in original_sources]
    assert signature(sources, 'control_partition', 'control_role') == signature(translated, 'control_partition', 'control_role')
    # Exact duplicates would confound even an image-level control. The existing
    # cohort contains none across different source IDs; verify before fitting.
    for rows, key in [(sources, 'image_sha256'), (crops, 'input_pixels_sha256')]:
        seen = defaultdict(set)
        for r in rows:
            if r.get(key): seen[r[key]].add(r['source_id'])
        assert all(len(v) == 1 for v in seen.values())
    reference_models = {}
    counts = []
    for code in CODES:
        for fold, ref_fold in [('A_to_B', 'L_to_B'), ('B_to_A', 'B_to_L')]:
            part, test = fold.split('_to_')
            fit = json.loads((REFERENCE / 'models' / (code+'_'+ref_fold) / 'completed.json').read_text())
            reference_models[code+'_'+ref_fold] = sha_file(REFERENCE / 'models' / (code+'_'+ref_fold) / 'completed.json')
            ids = {}
            row = {'name': code+'_'+fold, 'species_code': code, 'fold': fold, 'matched_reference_fold': ref_fold}
            for role in ['train', 'validation', 'test', 'reserve']:
                selected = [r for r in sources if r['species_code']==code and
                            (r['control_partition']==test if role=='test' else
                             r['control_partition']==part and r['control_role']==role)]
                valid = [r for r in selected if r['valid_crop_count']]
                ids[role] = {r['source_id'] for r in selected}
                row[role] = {'selected_sources':len(selected), 'valid_sources':len(valid),
                             'crops':sum(r['valid_crop_count'] for r in valid),
                             'label_source_counts':dict(Counter(r['label'] for r in valid)),
                             'label_crop_counts':dict(Counter({label:sum(r['valid_crop_count'] for r in valid if r['label']==label) for label in LABELS})),
                             'groups':sorted({r['group'] for r in valid})}
            assert row['train']['crops']==fit['n_train_crops']
            assert row['validation']['crops']==fit['n_validation_crops']
            ref_metrics=json.loads((REFERENCE/'results'/(code+'_'+ref_fold+'_metrics.json')).read_text())
            assert row['test']['valid_sources']==ref_metrics['scored_test_sources']
            assert row['test']['crops']==ref_metrics['crop']['n']
            assert not ids['train'] & ids['validation']
            assert not (ids['train'] | ids['validation'] | ids['reserve']) & ids['test']
            assert set.union(*ids.values()) == {r['source_id'] for r in sources if r['species_code']==code}
            assert len(row['train']['groups'])==len(row['validation']['groups'])==len(row['test']['groups'])==6
            counts.append(row)
    dump(ROOT/'manifests/prepared_sources.jsonl', sources)
    dump(ROOT/'manifests/crops.jsonl', crops)
    dump(ROOT/'manifests/assignments.jsonl', [{k:r[k] for k in ['source_id','species_code','group','place','label','label_index','valid_crop_count','control_partition','control_role']} for r in sources])
    weights = REFERENCE/'.cache/keras/models/weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5'
    shutil.copy2(weights, ROOT/'.cache/keras/models'/weights.name)
    for filename in ['runtime_probe.json','runtime_fit_smoke.json','runtime_packages.txt']:
        shutil.copy2(REFERENCE/'evidence'/filename, ROOT/'evidence'/('reference_'+filename))
    ref_protocol=json.loads((REFERENCE/'protocol.json').read_text())
    protocol = {
        'frozen_at_utc': stamp(), 'status':'Frozen before any random-control fit or prediction',
        'experiment':'Source-image-random, count-matched six-class control',
        'reference_root':str(REFERENCE), 'reference_summary_sha256':sha_file(REFERENCE/'results/summary.json'),
        'reference_protocol_sha256':sha_file(REFERENCE/'protocol.json'),
        'reference_crop_manifest_sha256':sha_file(REFERENCE/'manifests/crops.jsonl'),
        'reference_source_manifest_sha256':sha_file(REFERENCE/'manifests/prepared_sources.jsonl'),
        'reference_model_records_sha256':reference_models,
        'cohort_species_codes':CODES, 'selected_source_images':len(sources),
        'scored_source_images':sum(bool(r['valid_crop_count']) for r in sources),
        'leaf_crops':len(crops), 'base_setup_groups':36, 'class_order':LABELS,
        'split_seed':SEED, 'training_seed':42,
        'split_unit':'Original photograph source_id; all its leaf crops remain together. Different dates/views of the same physical setup may be in different subsets.',
        'randomization':'Within species, treatment label and number of valid leaf crops, uniformly permute sorted source IDs once. Assign fixed A/B train/validation/reserve slot counts matching original L/B train/validation/gap. A/B are random partitions, not actual places.',
        'matching':'Exact per-species, per-label original-photograph and valid-leaf counts in train, validation, reserve and test. Same complete selected cohort; no rescreening, recropping or replacement of failed annotations.',
        'outer_folds':[{'name':'A_to_B','matched_reference_fold':'L_to_B'},{'name':'B_to_A','matched_reference_fold':'B_to_L'}],
        'development_selection':'Random source images in the training-side random partition. The chronological two-day gap is replaced by a count-matched random reserve. No test-based checkpoint or hyperparameter selection.',
        'training':ref_protocol['training'], 'architecture':ref_protocol['architecture'],
        'input_preparation':ref_protocol['input_preparation'],
        'compute_matching':'Same batch size, examples per epoch, maximum epochs and early-stopping rules. Actual epochs and optimizer steps may differ because development losses differ; report these rather than claiming identical realized compute.',
        'initialization':'Generic ImageNet only; no fitted LOEO or published PhytoAssist moisture weights reused.',
        'imagenet_weights_sha256':sha_file(weights),
        'run_order':'03,08,10,13,14,15; A_to_B then B_to_A. Complete all 12 fits before test inference.',
        'evaluation':'Same crop and mean-leaf-probability source metrics as LOEO. Each eligible source is tested exactly once across the complementary two folds; report all three class metrics and each species/fold.',
        'comparison':'Compare paired per-source and per-crop predictions on the identical cohort with the completed LOEO run. Report pooled and equal-species metrics, per-species and count-matched fold differences.',
        'uncertainty':'5000 whole-setup bootstrap resamples stratified by species/treatment, paired across protocols for metric differences, seed 20261112. Descriptive conditional intervals only; two environments, one random partition and one model seed limit inference.',
        'interpretation':'This compares image-random with environment-held-out splitting at matched sample counts. Pot/setup overlap, environment coverage and temporal/development split change together. It does not isolate one shortcut mechanism, establish physiological ground truth, or validate all 15 classes/the full app.',
        'source_manifest_sha256':sha_file(ROOT/'manifests/prepared_sources.jsonl'),
        'crop_manifest_sha256':sha_file(ROOT/'manifests/crops.jsonl'),
        'assignment_sha256':sha_file(ROOT/'manifests/assignments.jsonl'),
        'exact_duplicate_inputs_across_distinct_source_ids':0,
        'prepare_script_sha256':sha_file(__file__)
    }
    write_json(ROOT/'manifests/matched_counts.json', {'folds':counts, 'all_count_checks_passed':True})
    write_json(ROOT/'protocol.json',protocol)
    write_json(ROOT/'manifests/preparation_summary.json',{
        'completed_at_utc':stamp(),'selected_sources':len(sources),'valid_sources':protocol['scored_source_images'],
        'crop_count':len(crops),'source_manifest_sha256':protocol['source_manifest_sha256'],
        'crop_manifest_sha256':protocol['crop_manifest_sha256'],'assignment_sha256':protocol['assignment_sha256'],
        'all_count_checks_passed':True})
    print(json.dumps({'frozen':True,'selected_sources':len(sources),'valid_sources':protocol['scored_source_images'],
                      'crops':len(crops),'matched_folds':len(counts),'all_counts_exact':True},indent=2))

if __name__=='__main__': main()
