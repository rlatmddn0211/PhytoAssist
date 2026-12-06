"""One held-out pass after all 12 fixed model fits have completed."""
from common import ROOT, CODES, LABELS, configure_tf, stamp, sha_file, write_json, read_jsonl
from collections import defaultdict, Counter
from pathlib import Path
import argparse
import json
import time
import numpy as np
from PIL import Image
import setuptools  # Explicit Python 3.12 distutils startup shim; no package change.

def metrics(cm):
    cm = np.asarray(cm, dtype=float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    recall = np.divide(tp, support, out=np.zeros(3), where=support != 0)
    precision = np.divide(tp, predicted, out=np.zeros(3), where=predicted != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(3), where=(precision + recall) != 0)
    return {
        'n': int(cm.sum()), 'accuracy': float(tp.sum() / cm.sum()),
        'balanced_accuracy': float(recall.mean()), 'macro_f1': float(f1.mean()),
        'confusion_matrix': cm.astype(int).tolist(), 'class_order': LABELS,
        'per_class': {LABELS[i]: {'support': int(support[i]), 'precision': float(precision[i]),
                                  'recall': float(recall[i]), 'f1': float(f1[i])}
                      for i in range(3)},
        'overwatered_predicted_normal_count': int(cm[1, 0]),
        'overwatered_predicted_normal_rate': float(cm[1, 0] / support[1]) if support[1] else None}

def confusion(rows):
    c = np.zeros((3, 3), dtype=int)
    for r in rows:
        c[r['label_index'], r['prediction_index']] += 1
    return c

def dump_jsonl(path, rows):
    with Path(path).open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

def bootstrap(source_rows):
    groups = defaultdict(list)
    for r in source_rows:
        groups[r['group']].append(r)
    strata = defaultdict(list)
    group_cms = {}
    for group, rows in groups.items():
        key = (rows[0]['species_code'], rows[0]['label_index'])
        assert len({(r['species_code'], r['label_index']) for r in rows}) == 1
        strata[key].append(group)
        group_cms[group] = confusion(rows)
    assert len(strata) == 18 and all(len(v) == 2 for v in strata.values())
    rng = np.random.default_rng(20261112)
    sample_values = defaultdict(list)
    for _ in range(5000):
        species_cms = {code: np.zeros((3,3), dtype=int) for code in CODES}
        accuracies = []
        for (code, label), names in sorted(strata.items()):
            for index in rng.integers(0, 2, size=2):
                cm = group_cms[names[index]]
                species_cms[code] += cm
                accuracies.append(float(np.trace(cm) / cm.sum()))
        pooled = metrics(sum(species_cms.values()))
        species_results = [metrics(cm) for cm in species_cms.values()]
        for key in ['accuracy', 'balanced_accuracy', 'macro_f1']:
            sample_values['pooled_source_' + key].append(pooled[key])
            sample_values['equal_species_' + key].append(float(np.mean([m[key] for m in species_results])))
        sample_values['equal_setup_group_accuracy'].append(float(np.mean(accuracies)))
    return {'method': 'Percentile bootstrap of whole test setup groups, stratified by species and irrigation treatment; two environment-specific groups per stratum',
            'resamples': 5000, 'seed': 20261112, 'cluster_count': 36,
            'interpretation': 'Descriptive intervals conditional on the fitted random-control models and cohort. Physical setups deliberately overlap training and test; two groups per species-treatment stratum and two environments cannot establish unseen-plant generalization.',
            'intervals_95_percent': {k: [float(v) for v in np.percentile(a, [2.5, 97.5])]
                                    for k, a in sample_values.items()}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    lock = json.loads((ROOT / 'run_lock.json').read_text())
    assert args.cpu == lock['force_cpu']
    for filename,digest in lock['implementation_sha256'].items():
        assert sha_file(ROOT/'scripts'/filename)==digest, filename
    run = json.loads((ROOT / 'logs/run_progress.json').read_text())
    assert run['state'] == 'all_training_complete' and len(run['completed_folds']) == 12
    assert not (ROOT / 'results/summary.json').exists(), 'Evaluation already complete; do not overwrite'
    for code in CODES:
        for fold in ['A_to_B', 'B_to_A']:
            out = ROOT / 'models' / (code + '_' + fold)
            done = json.loads((out / 'completed.json').read_text())
            assert done['model_sha256'] == sha_file(out / 'final.keras')
            assert done['run_lock_sha256'] == sha_file(ROOT / 'run_lock.json')
    write_json(ROOT / 'results/evaluation_started.json', {
        'started_at_utc': stamp(), 'all_12_fits_already_complete': True,
        'evaluation_script_sha256': sha_file(__file__),
        'run_lock_sha256': sha_file(ROOT / 'run_lock.json'),
        'input': 'Supplied selected-leaf bounding boxes; no plant/leaf detector, species routing or watering-date rule'})
    tf = configure_tf(args.cpu)
    if not args.cpu:
        assert tf.config.list_physical_devices('GPU'), 'Expected Metal GPU is unavailable'
    crop_rows = read_jsonl(ROOT / 'manifests/crops.jsonl')
    all_sources = read_jsonl(ROOT / 'manifests/prepared_sources.jsonl')
    assert sha_file(ROOT / 'manifests/crops.jsonl') == lock['crop_manifest_sha256']
    source_lookup = {r['source_id']: r for r in all_sources}
    crop_results, source_results, fold_results = [], [], []
    started = time.monotonic()
    for code in CODES:
        for fold in ['A_to_B', 'B_to_A']:
            name = code + '_' + fold
            test_partition = fold.split('_to_')[1]
            rows = [r for r in crop_rows if r['species_code'] == code and r['control_partition'] == test_partition]
            model_dir = ROOT / 'models' / name
            done = json.loads((model_dir / 'completed.json').read_text())
            assert not set(r['crop_id'] for r in rows) & set(done['train_crop_ids'] + done['validation_crop_ids'])
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(model_dir / 'final.keras', compile=False)
            @tf.function(input_signature=[tf.TensorSpec((None,224,224,3),tf.float32)])
            def infer(x):
                return model(x, training=False)
            predictions = []
            for start in range(0, len(rows), 32):
                batch_rows = rows[start:start + 32]
                for r in batch_rows:
                    assert sha_file(r['crop_path']) == r['crop_png_sha256'], r['crop_id']
                x = np.stack([np.asarray(Image.open(r['crop_path']).convert('RGB'), dtype=np.float32)
                              for r in batch_rows])
                p = infer(x).numpy()
                assert p.shape == (len(batch_rows),3) and np.all(np.isfinite(p))
                np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)
                predictions.extend(p.astype(float).tolist())
                write_json(ROOT / 'logs/evaluation_progress.json', {
                    'updated_at_utc': stamp(), 'fold': name,
                    'crops_done': min(start+32,len(rows)), 'crops_total': len(rows),
                    'elapsed_seconds': time.monotonic()-started})
            fold_crops = []
            by_source = defaultdict(list)
            for r,p in zip(rows,predictions):
                item = {k:r[k] for k in ['source_id','crop_id','species_code','plant_name',
                                       'group','place','date','view','label','label_index']}
                index = int(np.argmax(p))
                item.update(fold=fold, control_partition=r['control_partition'], control_role=r['control_role'], probabilities=p, prediction_index=index, prediction=LABELS[index])
                fold_crops.append(item)
                by_source[r['source_id']].append(item)
            fold_sources = []
            for source_id, leaves in sorted(by_source.items()):
                r = source_lookup[source_id]
                p = np.mean(np.asarray([leaf['probabilities'] for leaf in leaves]),axis=0)
                index = int(np.argmax(p))
                item = {k:r[k] for k in ['source_id','species_code','plant_name','group',
                                       'place','date','view','label','label_index']}
                item.update(fold=fold, control_partition=r['control_partition'], control_role=r['control_role'], leaf_crops=len(leaves), probabilities=p.tolist(),
                            prediction_index=index, prediction=LABELS[index])
                fold_sources.append(item)
            selected_n = sum(r['species_code']==code and r['control_partition']==test_partition for r in all_sources)
            source_m = metrics(confusion(fold_sources))
            correct = sum(r['label_index']==r['prediction_index'] for r in fold_sources)
            result = {'species_code': code, 'plant_name': rows[0]['plant_name'], 'fold': fold,
                      'matched_reference_fold': {'A_to_B':'L_to_B','B_to_A':'B_to_L'}[fold],
                      'selected_test_sources': selected_n, 'scored_test_sources': len(fold_sources),
                      'unscored_selected_test_sources': selected_n-len(fold_sources),
                      'correct_over_all_selected_sources': correct/selected_n,
                      'crop': metrics(confusion(fold_crops)), 'source': source_m,
                      'training_epochs': {s['stage']:s['epochs_run'] for s in done['stages']},
                      'training_elapsed_seconds': done['elapsed_seconds']}
            fold_results.append(result)
            crop_results.extend(fold_crops);source_results.extend(fold_sources)
            write_json(ROOT / 'results' / (name + '_metrics.json'),result)
            dump_jsonl(ROOT / 'results' / (name + '_crop_predictions.jsonl'),fold_crops)
            dump_jsonl(ROOT / 'results' / (name + '_source_predictions.jsonl'),fold_sources)
            print('EVALUATED', name, json.dumps(source_m), flush=True)
    assert len({r['source_id'] for r in source_results}) == len(source_results)
    assert len({r['crop_id'] for r in crop_results}) == len(crop_results) == len(crop_rows)
    species = []
    for code in CODES:
        selected_n = sum(r['species_code']==code for r in all_sources)
        source_rows = [r for r in source_results if r['species_code']==code]
        species.append({'species_code': code, 'plant_name': source_rows[0]['plant_name'],
                        'selected_sources': selected_n, 'scored_sources': len(source_rows),
                        'source': metrics(confusion(source_rows)),
                        'crop': metrics(confusion([r for r in crop_results if r['species_code']==code])),
                        'correct_over_all_selected_sources': sum(r['label_index']==r['prediction_index'] for r in source_rows)/selected_n})
    groups = []
    for group in sorted({r['group'] for r in source_results}):
        rs = [r for r in source_results if r['group']==group]
        correct = sum(r['label_index']==r['prediction_index'] for r in rs)
        groups.append({'group': group, 'species_code':rs[0]['species_code'],
                       'place':rs[0]['place'], 'label':rs[0]['label'], 'scored_sources':len(rs),
                       'accuracy': correct/len(rs), 'confusion_matrix': confusion(rs).tolist()})
    assert len(groups)==36
    result = {
        'completed_at_utc':stamp(), 'status':'complete', 'model_fits':12,
        'cohort_species_codes':CODES, 'base_setup_groups':36,
        'selected_sources':len(all_sources), 'scored_sources':len(source_results),
        'unscored_selected_sources':len(all_sources)-len(source_results), 'leaf_crops':len(crop_results),
        'source_aggregation':'Arithmetic mean of the supplied selected-leaf crop probability vectors within each original photograph; no model-driven leaf selection',
        'source':metrics(confusion(source_results)), 'crop':metrics(confusion(crop_results)),
        'correct_over_all_selected_sources':sum(r['label_index']==r['prediction_index'] for r in source_results)/len(all_sources),
        'equal_species':{k:float(np.mean([r['source'][k] for r in species]))
                         for k in ['accuracy','balanced_accuracy','macro_f1']},
        'equal_setup_group_accuracy':float(np.mean([r['accuracy'] for r in groups])),
        'species':species, 'folds':fold_results, 'groups':groups,
        'bootstrap':bootstrap(source_results),
        'limitations':[
            'Six fixed plant classes and the same selected source-image cohort as the LOEO experiment; not all 15 classes.',
            'Random assignment is at source-image level, with all crops of one image together. All six actual setup groups per plant class intentionally overlap training, development and test.',
            'A/B are random partitions whose per-label image/crop counts match the original L/B partitions; they are not environment labels.',
            'Labels are irrigation treatments inherited by leaves, not independently measured physiological leaf states or VWC.',
            'This is an annotated-leaf classifier control, not an app pipeline or watering-advice evaluation.',
            'All 12 fits preceded outer test inference. Same architecture, pixels, initialization source, batch size, per-label sample counts and stopping rules as LOEO.',
            'Realized early-stopping epochs may differ. The split-regimen comparison changes setup overlap, environment coverage and temporal/development allocation together; it does not identify an individual causal shortcut.',
            'Only one predefined random partition and one training seed; comparison is descriptive, not a multi-seed robustness study.'
        ],
        'evaluation_elapsed_seconds':time.monotonic()-started,
        'run_lock_sha256':sha_file(ROOT/'run_lock.json')}
    dump_jsonl(ROOT/'results/all_source_predictions.jsonl',source_results)
    dump_jsonl(ROOT/'results/all_crop_predictions.jsonl',crop_results)
    write_json(ROOT/'results/summary.json',result)
    print('EVALUATION_COMPLETE',json.dumps({k:result[k] for k in ['selected_sources','scored_sources','source','equal_species','equal_setup_group_accuracy']}),flush=True)

if __name__=='__main__':
    main()
