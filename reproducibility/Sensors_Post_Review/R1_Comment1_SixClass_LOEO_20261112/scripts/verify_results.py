"""Verify saved predictions, split independence, model provenance and metrics."""
from common import ROOT, LABELS, CODES, read_jsonl, sha_file, write_json, stamp
from collections import defaultdict
from datetime import datetime
import json
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, confusion_matrix, precision_recall_fscore_support)

summary = json.loads((ROOT/'results/summary.json').read_text())
assert summary['status']=='complete'
assert (ROOT/'logs/experiment_completed.json').exists()
lock = json.loads((ROOT/'run_lock.json').read_text())
assert lock['protocol_sha256']==sha_file(ROOT/'protocol.json')
assert lock['crop_manifest_sha256']==sha_file(ROOT/'manifests/crops.jsonl')
assert lock['source_manifest_sha256']==sha_file(ROOT/'manifests/selected_sources.jsonl')
for filename,digest in lock['implementation_sha256'].items():
    assert digest==sha_file(ROOT/'scripts'/filename), filename
inputs = read_jsonl(ROOT/'manifests/crops.jsonl')
input_by_id = {r['crop_id']:r for r in inputs}
selected = read_jsonl(ROOT/'manifests/prepared_sources.jsonl')
source_by_id = {r['source_id']:r for r in selected}
valid_ids = {r['source_id'] for r in selected if r['valid_crop_count']}
crop_rows = read_jsonl(ROOT/'results/all_crop_predictions.jsonl')
source_rows = read_jsonl(ROOT/'results/all_source_predictions.jsonl')
assert len(set(r['crop_id'] for r in crop_rows))==len(crop_rows)==len(inputs)
assert set(r['crop_id'] for r in crop_rows)==set(input_by_id)
assert len(set(r['source_id'] for r in source_rows))==len(source_rows)==len(valid_ids)
assert set(r['source_id'] for r in source_rows)==valid_ids
by_source = defaultdict(list)
for r in crop_rows:
    ref = input_by_id[r['crop_id']]
    for key in ['source_id','species_code','group','place','label','label_index']:
        assert r[key]==ref[key], (r['crop_id'],key)
    p=np.asarray(r['probabilities'])
    assert p.shape==(3,) and np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1))
    np.testing.assert_allclose(p.sum(),1,atol=1e-5)
    assert r['prediction_index']==int(np.argmax(p))
    assert r['prediction']==LABELS[r['prediction_index']]
    by_source[r['source_id']].append(p)
for r in source_rows:
    ref = source_by_id[r['source_id']]
    for key in ['species_code','group','place','label','label_index']:
        assert r[key]==ref[key], (r['source_id'],key)
    expected=np.mean(by_source[r['source_id']],axis=0)
    np.testing.assert_allclose(r['probabilities'],expected,atol=1e-12,rtol=1e-12)
    assert r['prediction_index']==int(np.argmax(expected))
    assert r['leaf_crops']==len(by_source[r['source_id']])

def check_metrics(rows, reported):
    y=[r['label_index'] for r in rows]
    p=[r['prediction_index'] for r in rows]
    assert reported['n']==len(rows)
    np.testing.assert_array_equal(reported['confusion_matrix'],confusion_matrix(y,p,labels=[0,1,2]))
    np.testing.assert_allclose(
        [reported['accuracy'],reported['balanced_accuracy'],reported['macro_f1']],
        [accuracy_score(y,p),balanced_accuracy_score(y,p),
         f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)],
        atol=1e-12,rtol=1e-12)
    pr, re, fs, support = precision_recall_fscore_support(y,p,labels=[0,1,2],zero_division=0)
    for i,label in enumerate(LABELS):
        item = reported['per_class'][label]
        np.testing.assert_allclose([item['precision'],item['recall'],item['f1']],
                                   [pr[i],re[i],fs[i]],atol=1e-12,rtol=1e-12)
        assert item['support']==int(support[i])

check_metrics(crop_rows,summary['crop'])
check_metrics(source_rows,summary['source'])
evaluation_start=datetime.fromisoformat(json.loads((ROOT/'results/evaluation_started.json').read_text())['started_at_utc'])
checks=[]
for item in summary['folds']:
    code=item['species_code']; fold=item['fold']; name=code+'_'+fold
    done=json.loads((ROOT/'models'/name/'completed.json').read_text())
    assert done['saved_model_development_prediction_parity']
    assert done['model_sha256']==sha_file(ROOT/'models'/name/'final.keras')
    assert done['run_lock_sha256']==sha_file(ROOT/'run_lock.json')
    assert datetime.fromisoformat(done['completed_at_utc'])<evaluation_start
    assert all(1<=stage['epochs_run']<=15 for stage in done['stages'])
    train={input_by_id[x]['group'] for x in done['train_crop_ids']}
    val={input_by_id[x]['group'] for x in done['validation_crop_ids']}
    train_sources={input_by_id[x]['source_id'] for x in done['train_crop_ids']}
    val_sources={input_by_id[x]['source_id'] for x in done['validation_crop_ids']}
    test=[r for r in source_rows if r['species_code']==code and r['fold']==fold]
    test_groups={r['group'] for r in test}
    test_sources={r['source_id'] for r in test}
    assert len(train)==len(val)==len(test_groups)==3
    assert train==val and not (train|val)&test_groups
    assert not train_sources&val_sources
    assert not (train_sources|val_sources)&test_sources
    check_metrics(test,item['source'])
    check_metrics([r for r in crop_rows if r['species_code']==code and r['fold']==fold],item['crop'])
    checks.append({'fold':name,'training_setup_groups':sorted(train),
                   'test_setup_groups':sorted(test_groups),
                   'shared_train_test_source_images':0,'shared_train_test_setup_groups':0,
                   'saved_model_hash_verified':True,'fit_finished_before_test_inference':True})
for item in summary['species']:
    code=item['species_code']
    check_metrics([r for r in source_rows if r['species_code']==code],item['source'])
    check_metrics([r for r in crop_rows if r['species_code']==code],item['crop'])
assert len(checks)==12 and summary['model_fits']==12
assert summary['selected_sources']==len(selected)
assert summary['unscored_selected_sources']==len(selected)-len(source_rows)
correct=sum(r['prediction_index']==r['label_index'] for r in source_rows)
np.testing.assert_allclose(summary['correct_over_all_selected_sources'],correct/len(selected))
assert summary['bootstrap']['cluster_count']==36
assert summary['bootstrap']['resamples']==5000
for interval in summary['bootstrap']['intervals_95_percent'].values():
    assert 0<=interval[0]<=interval[1]<=1
record={'verified_at_utc':stamp(),'status':'passed',
        'summary_sha256':sha_file(ROOT/'results/summary.json'),
        'source_predictions_sha256':sha_file(ROOT/'results/all_source_predictions.jsonl'),
        'crop_predictions_sha256':sha_file(ROOT/'results/all_crop_predictions.jsonl'),
        'scored_sources':len(source_rows),'scored_crops':len(crop_rows),
        'unique_source_ids_verified':True,'source_aggregation_verified':True,
        'metrics_independently_recomputed_with_sklearn':True,
        'all_fits_completed_before_held_out_inference':True,
        'protocol_and_implementation_hashes_verified':True,'fold_checks':checks}
write_json(ROOT/'results/verification.json',record)
print(json.dumps({k:v for k,v in record.items() if k!='fold_checks'},indent=2))
