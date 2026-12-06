"""Independent output and exact-count audit after the complete control run."""
from common import ROOT, CODES, LABELS, sha_file, read_jsonl, write_json, stamp
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import json
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support

protocol=json.loads((ROOT/'protocol.json').read_text())
reference=Path(protocol['reference_root'])
s=json.loads((ROOT/'results/summary.json').read_text())
lock=json.loads((ROOT/'run_lock.json').read_text())
assert (ROOT/'logs/experiment_completed.json').exists() and s['status']=='complete'
assert lock['protocol_sha256']==sha_file(ROOT/'protocol.json')
for fn,digest in lock['implementation_sha256'].items():assert sha_file(ROOT/'scripts'/fn)==digest
for key,fn in [('source_manifest_sha256','prepared_sources.jsonl'),('crop_manifest_sha256','crops.jsonl'),('assignment_sha256','assignments.jsonl')]:
    assert lock[key]==sha_file(ROOT/'manifests'/fn)
assert sha_file(reference/'results/summary.json')==protocol['reference_summary_sha256']
assert sha_file(reference/'manifests/prepared_sources.jsonl')==protocol['reference_source_manifest_sha256']
assert sha_file(reference/'manifests/crops.jsonl')==protocol['reference_crop_manifest_sha256']
for name,digest in protocol['reference_model_records_sha256'].items():
    assert sha_file(reference/'models'/name/'completed.json')==digest,name
sources=read_jsonl(ROOT/'manifests/prepared_sources.jsonl')
inputs=read_jsonl(ROOT/'manifests/crops.jsonl')
source_ref={r['source_id']:r for r in sources}
crop_ref={r['crop_id']:r for r in inputs}
old_sources={r['source_id']:r for r in read_jsonl(reference/'manifests/prepared_sources.jsonl')}
old_inputs={r['crop_id']:r for r in read_jsonl(reference/'manifests/crops.jsonl')}
for r in sources:assert {k:v for k,v in r.items() if not k.startswith('control_')}==old_sources[r['source_id']]
for r in inputs:assert {k:v for k,v in r.items() if not k.startswith('control_')}==old_inputs[r['crop_id']]
crop_rows=read_jsonl(ROOT/'results/all_crop_predictions.jsonl')
source_rows=read_jsonl(ROOT/'results/all_source_predictions.jsonl')
assert len({r['crop_id'] for r in crop_rows})==len(crop_rows)==len(inputs)==21380
assert {r['crop_id'] for r in crop_rows}==set(crop_ref)
valid_ids={r['source_id'] for r in sources if r['valid_crop_count']}
assert len({r['source_id'] for r in source_rows})==len(source_rows)==len(valid_ids)==10695
assert {r['source_id'] for r in source_rows}==valid_ids
by_source=defaultdict(list)
for r in crop_rows:
    ref=crop_ref[r['crop_id']]
    for k in ['source_id','species_code','group','place','label','label_index','control_partition','control_role']:
        assert r[k]==ref[k],(r['crop_id'],k)
    probs=np.asarray(r['probabilities'])
    assert probs.shape==(3,) and np.all(np.isfinite(probs)) and np.all((probs>=0)&(probs<=1))
    np.testing.assert_allclose(probs.sum(),1,atol=1e-5)
    assert int(np.argmax(probs))==r['prediction_index']
    assert LABELS[r['prediction_index']]==r['prediction']
    by_source[r['source_id']].append(probs)
for r in source_rows:
    ref=source_ref[r['source_id']]
    for k in ['species_code','group','place','label','label_index','control_partition','control_role']:
        assert r[k]==ref[k],(r['source_id'],k)
    p=np.mean(by_source[r['source_id']],axis=0)
    np.testing.assert_allclose(p,r['probabilities'],atol=1e-12,rtol=1e-12)
    assert int(np.argmax(p))==r['prediction_index']
    assert r['leaf_crops']==len(by_source[r['source_id']])

def verify_metrics(rows,metric):
    y=[r['label_index'] for r in rows]; p=[r['prediction_index'] for r in rows]
    assert metric['n']==len(rows)
    np.testing.assert_array_equal(metric['confusion_matrix'],confusion_matrix(y,p,labels=[0,1,2]))
    np.testing.assert_allclose([metric['accuracy'],metric['balanced_accuracy'],metric['macro_f1']],
        [accuracy_score(y,p),balanced_accuracy_score(y,p),f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)],atol=1e-12,rtol=1e-12)
    pr,re,fs,n=precision_recall_fscore_support(y,p,labels=[0,1,2],zero_division=0)
    for i,label in enumerate(LABELS):
        a=metric['per_class'][label]
        np.testing.assert_allclose([a['precision'],a['recall'],a['f1']],[pr[i],re[i],fs[i]],atol=1e-12,rtol=1e-12)
        assert a['support']==int(n[i])

verify_metrics(crop_rows,s['crop']);verify_metrics(source_rows,s['source'])
started=datetime.fromisoformat(json.loads((ROOT/'results/evaluation_started.json').read_text())['started_at_utc'])
fold_checks=[]
reference_summary=json.loads((reference/'results/summary.json').read_text())
for fold in s['folds']:
    code=fold['species_code'];name=code+'_'+fold['fold'];ref_name=code+'_'+fold['matched_reference_fold']
    done=json.loads((ROOT/'models'/name/'completed.json').read_text())
    old=json.loads((reference/'models'/ref_name/'completed.json').read_text())
    assert sha_file(ROOT/'models'/name/'final.keras')==done['model_sha256']
    assert done['run_lock_sha256']==sha_file(ROOT/'run_lock.json')
    assert done['saved_model_development_prediction_parity']
    assert datetime.fromisoformat(done['completed_at_utc'])<started
    assert done['class_weight']==old['class_weight']
    assert done['model_parameters']==old['model_parameters'] and done['backbone_layers']==old['backbone_layers']
    for role,key in [('train','train_crop_ids'),('validation','validation_crop_ids')]:
        actual=[crop_ref[i] for i in done[key]]
        baseline=[old_inputs[i] for i in old[key]]
        assert Counter(r['label'] for r in actual)==Counter(r['label'] for r in baseline)
        assert Counter((r['label'],source_ref[r['source_id']]['valid_crop_count']) for r in actual)==Counter((r['label'],old_sources[r['source_id']]['valid_crop_count']) for r in baseline)
        assert len({r['source_id'] for r in actual})==len({r['source_id'] for r in baseline})
        assert all(r['control_role']==role for r in actual)
    train_ids={crop_ref[i]['source_id'] for i in done['train_crop_ids']}
    val_ids={crop_ref[i]['source_id'] for i in done['validation_crop_ids']}
    test=[r for r in source_rows if r['species_code']==code and r['fold']==fold['fold']]
    test_ids={r['source_id'] for r in test}
    assert not train_ids&val_ids and not (train_ids|val_ids)&test_ids
    train_groups={source_ref[i]['group'] for i in train_ids}
    test_groups={source_ref[i]['group'] for i in test_ids}
    assert len(train_groups)==len(test_groups)==6 and train_groups==test_groups
    ref_fold=next(r for r in reference_summary['folds'] if r['species_code']==code and r['fold']==fold['matched_reference_fold'])
    assert fold['source']['n']==ref_fold['source']['n'] and fold['crop']['n']==ref_fold['crop']['n']
    for unit in ['source','crop']:
        assert [fold[unit]['per_class'][label]['support'] for label in LABELS]==[ref_fold[unit]['per_class'][label]['support'] for label in LABELS]
    verify_metrics(test,fold['source'])
    verify_metrics([r for r in crop_rows if r['species_code']==code and r['fold']==fold['fold']],fold['crop'])
    for stage in done['stages']:assert 1<=stage['epochs_run']<=15
    fold_checks.append({'fold':name,'matched_reference_fold':ref_name,'per_label_train_validation_test_counts_exact':True,
                        'source_image_overlap_train_test':0,'shared_physical_setup_groups':6,
                        'model_hash_and_pretest_completion_verified':True})
for species in s['species']:
    code=species['species_code']
    verify_metrics([r for r in source_rows if r['species_code']==code],species['source'])
    verify_metrics([r for r in crop_rows if r['species_code']==code],species['crop'])
assert s['selected_sources']==len(sources)==10706 and s['unscored_selected_sources']==11
assert len(fold_checks)==12
np.testing.assert_allclose(s['correct_over_all_selected_sources'],sum(r['prediction_index']==r['label_index'] for r in source_rows)/len(sources))
record={'verified_at_utc':stamp(),'status':'passed','summary_sha256':sha_file(ROOT/'results/summary.json'),
        'source_predictions_sha256':sha_file(ROOT/'results/all_source_predictions.jsonl'),
        'crop_predictions_sha256':sha_file(ROOT/'results/all_crop_predictions.jsonl'),
        'same_cohort_and_pixels_as_reference':True,'same_source_id_overlap_between_train_test':False,
        'physical_setup_overlap_intentionally_present':True,'per_label_sample_counts_and_class_weights_match_reference':True,
        'overlap_scope':'The same photograph and its leaf crops do not cross a model split; repeated observations of the same physical setup intentionally do. This check does not exclude near-duplicate views from different source IDs.',
        'metrics_recomputed_independently_with_sklearn':True,'all_fits_before_test_inference':True,'fold_checks':fold_checks}
write_json(ROOT/'results/verification.json',record)
print(json.dumps({k:v for k,v in record.items() if k!='fold_checks'},indent=2))
