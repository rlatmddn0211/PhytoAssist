"""Evaluate frozen new models once, retaining the verified original six results."""
from classification_inputs import *
import argparse,sys,time,fcntl
import numpy as np
sys.path.insert(0,str(OLD_LOEO/'scripts'))
import common as original
from evaluate_all import metrics,confusion

def dump(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def bootstrap(rows,paired_rows=None):
    groups=defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    names=sorted(groups);strata=defaultdict(list)
    for i,n in enumerate(names):
        rr=groups[n];strata[(rr[0]['species_code'],rr[0]['label_index'])].append(i)
    assert len(strata)==45 and all(len(v)==2 for v in strata.values())
    cms=np.stack([confusion(groups[n]) for n in names])
    rng=np.random.default_rng(20261112);nrep=5000;weights=np.zeros((nrep,len(names)),dtype=np.int16)
    for _,indices in sorted(strata.items()):
        draw=rng.choice(indices,size=(nrep,2),replace=True)
        for col in draw.T:np.add.at(weights,(np.arange(nrep),col),1)
    def values(c):
        support=c.sum(axis=2);predicted=c.sum(axis=1);tp=np.diagonal(c,axis1=1,axis2=2)
        return {'accuracy':tp.sum(axis=1)/c.sum(axis=(1,2)),
                'balanced_accuracy':np.divide(tp,support,out=np.zeros_like(tp,dtype=float),where=support>0).mean(axis=1),
                'macro_f1':np.divide(2*tp,support+predicted,out=np.zeros_like(tp,dtype=float),where=support+predicted>0).mean(axis=1)}
    pooled=values(np.einsum('rg,gab->rab',weights,cms))
    equal=defaultdict(list)
    for code in CODES:
        idx=[i for i,n in enumerate(names) if groups[n][0]['species_code']==code]
        sm=values(np.einsum('rg,gab->rab',weights[:,idx],cms[idx]))
        for k,v in sm.items():equal[k].append(v)
    ci={f'pooled_source_{k}':np.percentile(v,[2.5,97.5]).tolist() for k,v in pooled.items()}
    ci.update({f'equal_species_{k}':np.percentile(np.mean(v,axis=0),[2.5,97.5]).tolist() for k,v in equal.items()})
    groupacc=np.trace(cms,axis1=1,axis2=2)/cms.sum(axis=(1,2))
    ci['equal_setup_group_accuracy']=np.percentile(weights@groupacc/len(names),[2.5,97.5]).tolist()
    result={'method':'Whole setup group percentile bootstrap stratified by species and treatment',
            'resamples':nrep,'seed':20261112,'cluster_count':90,'intervals_95_percent':ci,
            'interpretation':'Conditional descriptive uncertainty with two environments per species-treatment stratum; not population or new-household generalization.'}
    if paired_rows is not None:
        old={r['source_id']:r for r in paired_rows};assert set(old)=={r['source_id'] for r in rows}
        before=np.stack([confusion([old[r['source_id']] for r in groups[n]]) for n in names])
        b=values(np.einsum('rg,gab->rab',weights,before))
        result['paired_random_minus_holdout_95ci']={k:np.percentile(pooled[k]-b[k],[2.5,97.5]).tolist() for k in pooled}
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=STAGES,required=True);a=ap.parse_args()
    kind=a.kind;stage=STAGES[kind];out=ROOT/stage;results=out/'results';results.mkdir(exist_ok=True)
    guard=(results/'process.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock=assert_frozen(kind);install_pause_signal();check_pause(stage)
    done_records={}
    for code in CODES:
        for fold in FOLDS[kind]:
            loc=model_location(kind,code,fold);done=json.loads((loc/'completed.json').read_text())
            assert done['model_sha256']==sha(loc/'final.keras')
            if code in NEW_CODES:assert done['run_lock_sha256']==sha(out/'run_lock.json')
            done_records[code+'_'+fold]=done
    sources,crops=sources_and_crops(kind);source_lookup={r['source_id']:r for r in sources}
    tf=None;crop_results=[];source_results=[];fold_results=[];started=time.monotonic()
    for code in CODES:
        for fold in FOLDS[kind]:
            name=code+'_'+fold;check_pause(stage,current_fold=name)
            selected=select(sources,kind,code,fold,'test');test=select(crops,kind,code,fold,'test')
            done=done_records[name]
            assert not {r['crop_id'] for r in test}&set(done['train_crop_ids']+done['validation_crop_ids'])
            if code in OLD_CODES:
                ref=(OLD_LOEO if kind=='holdout' else OLD_RANDOM)/'results'
                fc=read_rows(ref/(name+'_crop_predictions.jsonl'));fs=read_rows(ref/(name+'_source_predictions.jsonl'))
                assert {r['crop_id'] for r in fc}=={r['crop_id'] for r in test}
                assert {r['source_id'] for r in fs}=={r['source_id'] for r in test}
                m=json.loads((ref/(name+'_metrics.json')).read_text())
            elif (results/(name+'_completed.json')).exists():
                v=json.loads((results/(name+'_completed.json')).read_text())
                for n,h in v['file_hashes'].items():assert sha(results/n)==h
                fc=read_rows(results/(name+'_crop_predictions.jsonl'));fs=read_rows(results/(name+'_source_predictions.jsonl'))
                m=json.loads((results/(name+'_metrics.json')).read_text())
            else:
                if tf is None:tf=original.configure_tf(False)
                tf.keras.backend.clear_session()
                model=tf.keras.models.load_model(model_location(kind,code,fold)/'final.keras',compile=False)
                @tf.function(input_signature=[tf.TensorSpec((None,224,224,3),tf.float32)])
                def infer(x):return model(x,training=False)
                from PIL import Image
                probs=[]
                for start in range(0,len(test),32):
                    check_pause(stage,current_fold=name,crops_completed=start,crops_total=len(test))
                    batch=test[start:start+32]
                    for r in batch:assert sha(r['crop_path'])==r['crop_png_sha256']
                    arr=np.stack([np.asarray(Image.open(r['crop_path']).convert('RGB'),dtype=np.float32) for r in batch])
                    pp=infer(arr).numpy();assert pp.shape==(len(batch),3) and np.isfinite(pp).all()
                    np.testing.assert_allclose(pp.sum(axis=1),1,atol=1e-5)
                    probs.extend(pp.astype(float).tolist())
                    progress(stage,'evaluating',current_fold=name,crops_completed=min(start+32,len(test)),crops_total=len(test))
                fc=[];by_source=defaultdict(list)
                for r,p in zip(test,probs):
                    row={k:r[k] for k in ['source_id','crop_id','species_code','plant_name','group','place','date','view','label','label_index']}
                    idx=int(np.argmax(p));row.update(fold=fold,probabilities=p,prediction_index=idx,prediction=LABELS[idx])
                    fc.append(row);by_source[r['source_id']].append(row)
                fs=[]
                for sid,leaves in sorted(by_source.items()):
                    r=source_lookup[sid];p=np.mean(np.asarray([v['probabilities'] for v in leaves]),axis=0);idx=int(np.argmax(p))
                    row={k:r[k] for k in ['source_id','species_code','plant_name','group','place','date','view','label','label_index']}
                    row.update(fold=fold,leaf_crops=len(leaves),probabilities=p.tolist(),prediction_index=idx,prediction=LABELS[idx]);fs.append(row)
                m={'species_code':code,'plant_name':test[0]['plant_name'],'fold':fold,
                   'selected_test_sources':len(selected),'scored_test_sources':len(fs),'unscored_selected_test_sources':len(selected)-len(fs),
                   'correct_over_all_selected_sources':sum(r['label_index']==r['prediction_index'] for r in fs)/len(selected),
                   'source':metrics(confusion(fs)),'crop':metrics(confusion(fc)),
                   'training_epochs':{s['stage']:s['epochs_run'] for s in done['stages']},'training_elapsed_seconds':done['elapsed_seconds']}
                if kind=='random':m['matched_reference_fold']={'A_to_B':'L_to_B','B_to_A':'B_to_L'}[fold]
                dump(results/(name+'_crop_predictions.jsonl'),fc);dump(results/(name+'_source_predictions.jsonl'),fs)
                write(results/(name+'_metrics.json'),m)
                write(results/(name+'_completed.json'),{'completed_utc':stamp(),'file_hashes':{name+s:sha(results/(name+s)) for s in ['_crop_predictions.jsonl','_source_predictions.jsonl','_metrics.json']}})
                print('EVALUATED',kind,name,json.dumps(m['source']),flush=True)
            assert len(fc)==len(test)
            crop_results.extend(fc);source_results.extend(fs);fold_results.append(m)
    assert len({r['crop_id'] for r in crop_results})==len(crop_results)==len(crops)
    assert len({r['source_id'] for r in source_results})==len(source_results)==24705
    species=[];groups=[]
    for code in CODES:
        ss=[r for r in source_results if r['species_code']==code];cc=[r for r in crop_results if r['species_code']==code]
        n=sum(r['species_code']==code for r in sources)
        species.append({'species_code':code,'plant_name':ss[0]['plant_name'],'selected_sources':n,'scored_sources':len(ss),
                        'source':metrics(confusion(ss)),'crop':metrics(confusion(cc)),
                        'correct_over_all_selected_sources':sum(r['label_index']==r['prediction_index'] for r in ss)/n})
    for group in sorted({r['group'] for r in source_results}):
        ss=[r for r in source_results if r['group']==group];m=metrics(confusion(ss))
        groups.append({'group':group,'species_code':ss[0]['species_code'],'label':ss[0]['label'],
                       'scored_sources':len(ss),'accuracy':m['accuracy'],'confusion_matrix':m['confusion_matrix']})
    summary={'completed_utc':stamp(),'status':'complete','kind':kind,'species_count':15,'new_model_fits':18,'reused_model_fits':12,
             'selected_sources':len(sources),'scored_sources':len(source_results),'unscored_selected_sources':24,'leaf_crops':len(crops),
             'source':metrics(confusion(source_results)),'crop':metrics(confusion(crop_results)),
             'correct_over_all_selected_sources':sum(r['label_index']==r['prediction_index'] for r in source_results)/len(sources),
             'equal_species':{k:float(np.mean([r['source'][k] for r in species])) for k in ['accuracy','balanced_accuracy','macro_f1']},
             'equal_setup_group_accuracy':float(np.mean([r['accuracy'] for r in groups])),
             'species':species,'folds':fold_results,'groups':groups,'bootstrap':bootstrap(source_results),
             'limitations':lock['limitations'],'run_lock_sha256':sha(out/'run_lock.json')}
    dump(results/'all_crop_predictions.jsonl',crop_results);dump(results/'all_source_predictions.jsonl',source_results)
    write(results/'summary.json',summary)
    write(results/'verification.json',{'status':'passed','summary_sha256':sha(results/'summary.json'),
          'same_cohort_all_sources_scored_once':True,'models_verified_before_inference':True,'unscored_inputs_retained_in_denominator':True,
          'three_class_metrics_reported':True,'old_six_reused_with_membership_checks':True})
    if kind=='random':
        hold=ROOT/STAGES['holdout']/'results';before=json.loads((hold/'summary.json').read_text())
        paired=bootstrap(source_results,read_rows(hold/'all_source_predictions.jsonl'))
        comparison={'created_utc':stamp(),'same_cohort':True,'count_matching_verified':True,
                    'environment_held_out':before['source'],'image_random':summary['source'],
                    'random_minus_holdout':{k:summary['source'][k]-before['source'][k] for k in ['accuracy','balanced_accuracy','macro_f1']},
                    'paired_uncertainty':paired,'per_species':[{'code':code,
                       'environment_held_out':next(s['source'] for s in before['species'] if s['species_code']==code),
                       'image_random':next(s['source'] for s in species if s['species_code']==code)} for code in CODES],
                    'scope':'Split sensitivity at matched sample counts. Pot overlap, environment coverage and development-time structure change together.'}
        write(results/'comparison.json',comparison)
    progress(stage,'complete',completed_folds=30,total_folds=30,source_accuracy=summary['source']['accuracy'],summary_path=str(results/'summary.json'))
    print('CLASSIFICATION_COMPLETE',kind,json.dumps(summary['source']),flush=True)

if __name__=='__main__':main()
