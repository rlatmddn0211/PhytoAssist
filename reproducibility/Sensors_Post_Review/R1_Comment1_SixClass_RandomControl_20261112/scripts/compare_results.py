"""Paired, descriptive comparison on the identical source-image cohort."""
from common import ROOT, CODES, read_jsonl, write_json, sha_file, stamp
from evaluate_all import metrics, confusion
from collections import defaultdict, Counter
from pathlib import Path
import json
import math
from datetime import datetime
import numpy as np

protocol=json.loads((ROOT/'protocol.json').read_text())
reference=Path(protocol['reference_root'])
verified=json.loads((ROOT/'results/verification.json').read_text())
assert verified['status']=='passed' and verified['summary_sha256']==sha_file(ROOT/'results/summary.json')
assert sha_file(reference/'results/summary.json')==protocol['reference_summary_sha256']
old=json.loads((reference/'results/summary.json').read_text())
new=json.loads((ROOT/'results/summary.json').read_text())
pause_file=ROOT/'logs/pause_state.json'
pause_records=[]
if pause_file.exists():
    pause=json.loads(pause_file.read_text())
    for event in pause.get('resume_events',[]):
        pause_records.append({
            'fold':pause['current_fold'],
            'paused_at_utc':pause['paused_at_utc'],
            'resumed_at_utc':event['resumed_at_utc'],
            'wall_clock_pause_seconds':(datetime.fromisoformat(event['resumed_at_utc'])-datetime.fromisoformat(pause['paused_at_utc'])).total_seconds(),
            'mechanism':event['mechanism']})
old_rows=read_jsonl(reference/'results/all_source_predictions.jsonl')
new_rows=read_jsonl(ROOT/'results/all_source_predictions.jsonl')
old_by_id={r['source_id']:r for r in old_rows}
assert set(old_by_id)=={r['source_id'] for r in new_rows}
for r in new_rows:
    for key in ['species_code','group','label','label_index']:
        assert r[key]==old_by_id[r['source_id']][key]

def comparison(a,b):
    return {'environment_held_out':{k:a[k] for k in ['n','accuracy','balanced_accuracy','macro_f1']},
            'image_random':{k:b[k] for k in ['n','accuracy','balanced_accuracy','macro_f1']},
            'random_minus_held_out':{'accuracy_percentage_points':100*(b['accuracy']-a['accuracy']),
                                     'balanced_accuracy_percentage_points':100*(b['balanced_accuracy']-a['balanced_accuracy']),
                                     'macro_f1':b['macro_f1']-a['macro_f1']}}

by_group=defaultdict(list)
for r in new_rows:by_group[r['group']].append(r)
strata=defaultdict(list); matrices={}
for group,rows in by_group.items():
    strata[(rows[0]['species_code'],rows[0]['label_index'])].append(group)
    matrices[group]=(confusion([old_by_id[r['source_id']] for r in rows]),confusion(rows))
assert len(strata)==18 and all(len(v)==2 for v in strata.values())
rng=np.random.default_rng(20261112)
replicates=defaultdict(list)
for _ in range(5000):
    a=np.zeros((3,3),dtype=int);b=np.zeros((3,3),dtype=int)
    for _,groups in sorted(strata.items()):
        groups=sorted(groups)
        for i in rng.integers(0,2,size=2):
            ma,mb=matrices[groups[i]];a+=ma;b+=mb
    am,bm=metrics(a),metrics(b)
    for key in ['accuracy','balanced_accuracy','macro_f1']:
        replicates[key].append(bm[key]-am[key])
intervals={k:np.percentile(v,[2.5,97.5]).tolist() for k,v in replicates.items()}
species=[]
for code in CODES:
    a=next(s for s in old['species'] if s['species_code']==code)
    b=next(s for s in new['species'] if s['species_code']==code)
    species.append({'species_code':code,'plant_name':b['plant_name'],
                    'source':comparison(a['source'],b['source']),'crop':comparison(a['crop'],b['crop'])})
folds=[]
for b in new['folds']:
    code=b['species_code'];ref_fold=b['matched_reference_fold']
    a=next(s for s in old['folds'] if s['species_code']==code and s['fold']==ref_fold)
    old_fit=json.loads((reference/'models'/(code+'_'+ref_fold)/'completed.json').read_text())
    new_fit=json.loads((ROOT/'models'/(code+'_'+b['fold'])/'completed.json').read_text())
    assert old_fit['n_train_crops']==new_fit['n_train_crops'] and old_fit['n_validation_crops']==new_fit['n_validation_crops']
    def compute(fit):
        per_epoch=math.ceil(fit['n_train_crops']/32)
        return {'epochs':{s['stage']:s['epochs_run'] for s in fit['stages']},
                'optimizer_steps':per_epoch*sum(s['epochs_run'] for s in fit['stages']),
                'elapsed_seconds_as_recorded':fit['elapsed_seconds'],
                'timing_note':'Recorded elapsed time is not a compute-performance measure. The image-random 10_A_to_B fit was paused and resumed in memory; its timer includes interruption time and may exclude system sleep.'}
    folds.append({'species_code':code,'random_fold':b['fold'],'matched_reference_fold':ref_fold,
                  'train_crops_per_epoch':new_fit['n_train_crops'],'validation_crops':new_fit['n_validation_crops'],
                  'source':comparison(a['source'],b['source']),'crop':comparison(a['crop'],b['crop']),
                  'compute':{'environment_held_out':compute(old_fit),'image_random':compute(new_fit)}})
paired=Counter()
for r in new_rows:
    o=old_by_id[r['source_id']]
    a=o['prediction_index']==o['label_index'];b=r['prediction_index']==r['label_index']
    paired[('held_out_correct' if a else 'held_out_wrong')+'__'+('random_correct' if b else 'random_wrong')]+=1
result={
    'created_at_utc':stamp(),'status':'complete','same_source_cohort':True,
    'selected_sources':new['selected_sources'],'scored_sources':new['scored_sources'],'leaf_crops':new['leaf_crops'],
    'source':comparison(old['source'],new['source']),'crop':comparison(old['crop'],new['crop']),
    'equal_species':{
        'environment_held_out':old['equal_species'],
        'image_random':new['equal_species'],
        'random_minus_held_out':{k:new['equal_species'][k]-old['equal_species'][k]
                                 for k in ['accuracy','balanced_accuracy','macro_f1']}},
    'equal_setup_group_accuracy':{
        'environment_held_out':old['equal_setup_group_accuracy'],
        'image_random':new['equal_setup_group_accuracy'],
        'random_minus_held_out':new['equal_setup_group_accuracy']-old['equal_setup_group_accuracy']},
    'species':species,'count_matched_folds':folds,'paired_source_correctness_counts':dict(paired),
    'paired_bootstrap':{'resamples':5000,'seed':20261112,'cluster_count':36,
        'unit':'Whole setup group, stratified by plant class and irrigation treatment; the same group draws are applied to both protocols.',
        'difference':'Image-random minus environment-held-out',
        'intervals_95_percent':{'accuracy_percentage_points':[100*x for x in intervals['accuracy']],
                                'balanced_accuracy_percentage_points':[100*x for x in intervals['balanced_accuracy']],
                                'macro_f1':intervals['macro_f1']},
        'limitation':'Descriptive and conditional on fitted models, this cohort, one random partition and one model seed; only two environment-specific groups per stratum. No independent-image significance test or population-generalization claim.'},
    'matching_verified':['Identical selected source images and exact cached input pixels',
        'Exact per-class and per-label training, validation and test source-image/leaf-crop counts',
        'Same generic ImageNet initialization source, architecture, batch size, augmentation, optimizer schedule and stopping rules',
        'Every valid source image tested once under each protocol; all its leaf crops kept together',
        'No model or threshold selection on either control test partition'],
    'differences_that_remain':['Physical-setup overlap and environment coverage change together',
        'Development data are source-random in the control but later dates in LOEO; random reserve matches the chronological gap count',
        'Actual early-stopping epochs and optimizer steps can differ; stage budgets and examples per epoch are identical',
        'Training and test memberships differ even though their per-label counts and combined cohort are the same'],
    'scope':'Additional split-sensitivity control for six treatment-label classifiers; no physiological water-state ground truth, full-pipeline evaluation or all-15-class claim.',
    'execution_interruptions':pause_records,
    'reference_summary_sha256':sha_file(reference/'results/summary.json'),
    'control_summary_sha256':sha_file(ROOT/'results/summary.json'),
    'control_verification_sha256':sha_file(ROOT/'results/verification.json')}
write_json(ROOT/'results/comparison.json',result)
print(json.dumps({k:result[k] for k in ['status','source','crop','paired_bootstrap']},indent=2))
