"""Freeze both matched designs before any new classifier is fitted."""
from classification_inputs import *
import numpy as np

def main():
    sources,crops=sources_and_crops('holdout')
    assert len(sources)==24729 and len(crops)==49323
    out=ROOT/STAGES['random'];out.mkdir(parents=True,exist_ok=True)
    assignment_path=out/'assignments.jsonl'
    if not assignment_path.exists():
        oldassign=read_rows(OLD_RANDOM/'manifests/assignments.jsonl')
        assignment={r['source_id']:{k:r[k] for k in ['control_partition','control_role']} for r in oldassign}
        assert len(assignment)==10706
        target=Counter();strata=defaultdict(list)
        part={'L':'A','B':'B'};role={'train':'train','validation':'validation','gap':'reserve'}
        for r in sources:
            if r['species_code'] in OLD_CODES:continue
            key=(r['species_code'],r['label'],r['valid_crop_count'])
            strata[key].append(r)
            target[key+(part[r['place']],role[r['development_role']])]+=1
        rng=np.random.default_rng(20261112)
        for key,rr in sorted(strata.items()):
            rr=sorted(rr,key=lambda r:r['source_id'])
            rr=[rr[i] for i in rng.permutation(len(rr))];start=0
            for p in ['A','B']:
                for role_name in ['train','validation','reserve']:
                    n=target[key+(p,role_name)]
                    for r in rr[start:start+n]:assignment[r['source_id']]={'control_partition':p,'control_role':role_name}
                    start+=n
            assert start==len(rr)
        assert len(assignment)==len(sources)
        with assignment_path.open('w') as f:
            for sid,a in sorted(assignment.items()):f.write(json.dumps({'source_id':sid,**a},sort_keys=True)+'\n')
    random_sources,random_crops=sources_and_crops('random')
    counts=[]
    for code in CODES:
        for fold,random_fold in zip(FOLDS['holdout'],FOLDS['random']):
            entry={'code':code,'holdout_fold':fold,'random_fold':random_fold,'subsets':{}}
            for subset in ['train','validation','test','gap']:
                a=select(sources,'holdout',code,fold,subset)
                b=select(random_sources,'random',code,random_fold,subset)
                count=lambda rr:Counter((r['label'],r['valid_crop_count']) for r in rr)
                assert count(a)==count(b),(code,fold,subset)
                ca=select(crops,'holdout',code,fold,subset);cb=select(random_crops,'random',code,random_fold,subset)
                assert Counter(r['label'] for r in ca)==Counter(r['label'] for r in cb)
                if subset!='gap': assert set(r['label'] for r in ca)==set(LABELS)
                entry['subsets'][subset]={'source_count':len(a),'crop_count':len(ca),'crop_label_counts':dict(Counter(r['label'] for r in ca))}
            for kind,rows,fl in [('holdout',sources,fold),('random',random_sources,random_fold)]:
                ss=[{r['source_id'] for r in select(rows,kind,code,fl,x)} for x in ['train','validation','test','gap']]
                assert len(set.union(*ss))==sum(map(len,ss))
            if code in OLD_CODES:
                for kind,rows,fl in [('holdout',crops,fold),('random',random_crops,random_fold)]:
                    model=model_location(kind,code,fl);done=json.loads((model/'completed.json').read_text())
                    assert sha(model/'final.keras')==done['model_sha256']
                    for subset,field in [('train','train_crop_ids'),('validation','validation_crop_ids')]:
                        assert {r['crop_id'] for r in select(rows,kind,code,fl,subset)}==set(done[field])
            counts.append(entry)
    write(ROOT/'matched_design_verification.json',{'created_utc':stamp(),'passed':True,'fold_pairs':counts,'old_six_membership_and_models_verified':True})
    base=json.loads((DATA/'protocol.json').read_text())
    common_scripts=['classification_inputs.py','train_fold.py','evaluate_classification.py','shared.py']
    for kind,stage in STAGES.items():
        out=ROOT/stage;out.mkdir(exist_ok=True)
        lock={'frozen_utc':stamp(),'kind':kind,'stage':stage,'input_hashes':input_hashes(),
              'implementation_hashes':{n:sha(ROOT/'scripts'/n) for n in common_scripts},
              'original_common_sha256':sha(OLD_LOEO/'scripts/common.py'),
              'original_runtime':'TensorFlow 2.18.1, tensorflow-metal 1.2.0; same six-class venv',
              'all_species':CODES,'reused_species':OLD_CODES,'new_species':NEW_CODES,
              'training':base['training'],'architecture':base['architecture'],'input_preparation':base['input_preparation'],
              'cohort_variant':'primary same-protocol sample only; all-available sparse variant not mixed into primary analysis',
              'selected_sources':len(sources),'leaf_crops':len(crops),'force_cpu':False,
              'complete_all_new_fits_before_new_test_inference':True,
              'storage_change':'Store one uncompiled inference model after verifying development prediction parity; duplicate temporary stage checkpoints removed only after completion.',
              'pause':'SIGSTOP at a batch boundary preserves live optimizer/model/generator state; SIGCONT resumes same process. Completed folds persist across process restarts.',
              'limitations':['Treatment-label classification; not physiological ground truth','Environment and physical setup vary together','Nine sparse setups have few observed dates; all class counts retained explicitly']}
        if kind=='random':
            lock.update(assignments_sha256=sha(assignment_path),split_seed=20261112,
                        old_assignments_reused=True,new_assignment_order='Sorted new-species/label/crop-count strata only; single RNG seeded 20261112',
                        matching='Exact source and leaf counts per species, label, subset and original leaf count')
        dest=out/'run_lock.json'
        if dest.exists():
            prev=json.loads(dest.read_text())
            for k,v in lock.items():
                if k!='frozen_utc':assert prev[k]==v,k
        else:write(dest,lock)
    print('CLASSIFIER_DESIGNS_FROZEN: 30 matched fold pairs; 12 existing fits retained per design; 18 new fits per design',flush=True)

if __name__=='__main__':main()
