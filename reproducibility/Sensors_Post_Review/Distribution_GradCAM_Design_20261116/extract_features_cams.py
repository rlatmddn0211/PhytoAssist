"""Frozen weights, GAP features, exact final-layer Grad-CAM, source-photo cache."""
from runtime_common import *
import argparse, gc, traceback
import numpy as np
from PIL import Image
from collections import defaultdict

def extractor(tf,model):
    gaps=[l for l in model.layers if isinstance(l,tf.keras.layers.GlobalAveragePooling2D)]
    assert gaps
    gap=gaps[-1];dense=model.layers[-1]
    assert not gap.keepdims
    assert isinstance(dense,tf.keras.layers.Dense) and dense.units==3
    after=model.layers[model.layers.index(gap)+1:]
    assert all(isinstance(l,(tf.keras.layers.Dropout,tf.keras.layers.Dense)) for l in after)
    assert len([l for l in after if isinstance(l,tf.keras.layers.Dense)])==1
    conv=gap.input
    part=tf.keras.Model(model.inputs,[gap.output,model.output,conv])
    return part,gap,dense

def cam_array(spatial,kernel):
    h,w=spatial.shape[1:3]
    return np.maximum(np.einsum('nhwc,ck->nhwk',spatial,kernel)/(h*w),0).astype(np.float32)

def validate_gradient(tf,spatial,dense):
    acts=tf.convert_to_tensor(spatial[:2]);kernel,bias=dense.get_weights();errors=[]
    for c in range(3):
        with tf.GradientTape() as tape:
            tape.watch(acts)
            score=tf.reduce_sum(tf.matmul(tf.reduce_mean(acts,axis=(1,2)),dense.kernel)[:,c]+dense.bias[c])
        grad=tape.gradient(score,acts)
        assert grad is not None
        alpha=tf.reduce_mean(grad,axis=(1,2))
        actual=tf.nn.relu(tf.einsum('nhwc,nc->nhw',acts,alpha)).numpy()
        expected=cam_array(spatial[:2],kernel)[:,:,:,c]
        errors.append(float(np.max(np.abs(actual-expected))))
        np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-4)
    return errors

def similarity(a,b):
    from scipy.stats import spearmanr
    a=np.asarray(a,float).ravel();b=np.asarray(b,float).ravel()
    if a.max()==0 or b.max()==0:return {'spearman':None,'normalized_l1':None,'zero_map':True}
    rho=spearmanr(a,b).statistic
    aa=a/a.sum();bb=b/b.sum()
    return {'spearman':float(rho) if np.isfinite(rho) else None,'normalized_l1':float(np.abs(aa-bb).sum()),'zero_map':False}

def sanity(tf,model,subset,original_maps,original_preds):
    # One fixed source/crop per setup, independent of correctness or CAM shape.
    grouped=defaultdict(list)
    for r in subset:grouped[r['group']].append(r)
    chosen=[sorted(v,key=lambda r:hashlib.sha256(('sanity|'+r['crop_id']).encode()).hexdigest())[0] for v in grouped.values()]
    if not chosen:return []
    clone=tf.keras.models.clone_model(model)
    fresh={l.name:l.get_weights() for l in clone.layers}
    clone.set_weights(model.get_weights());head=clone.layers[-1]
    x=np.stack([np.asarray(Image.open(r['crop_path']).convert('RGB'),np.float32) for r in chosen])
    out=[]
    for stage in ['head_randomized','head_and_last_block_randomized']:
        if stage=='head_randomized':head.set_weights(fresh[head.name])
        else:
            found=False
            for l in clone.layers:
                if 'expanded_conv_14' in l.name.replace('/','_'):found=True
                if found and l.weights:l.set_weights(fresh[l.name])
            assert found,'Last MobileNetV3 block not found'
        part,_,dense=extractor(tf,clone);_,probs,acts=part(x,training=False)
        maps=cam_array(acts.numpy(),dense.get_weights()[0]);probs=probs.numpy()
        for r,m,p in zip(chosen,maps,probs):
            c=original_preds[r['crop_id']]
            out.append({'crop_id':r['crop_id'],'source_id':r['source_id'],'group':r['group'],'stage':stage,
                        'fixed_original_predicted_index':c,'new_prediction_index':int(p.argmax()),
                        **similarity(original_maps[r['crop_id']][:,:,c],m[:,:,c])})
    del clone
    return out

def run_one(tf,entry,all_sources,all_crops,cam_sources,old_predictions,smoke=False):
    kind=entry['kind'];name=entry['model_id'];code=name.split('_')[0]
    out=ROOT/'BC_models'/kind/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():return
    guard();start=time.monotonic()
    expected=entry['recorded_sha256'];actual=sha(entry['path']);assert actual==expected
    model=tf.keras.models.load_model(entry['path'],compile=False)
    part,gap,dense=extractor(tf,model);kernel,bias=dense.get_weights()
    crops=[r for r in all_crops if r['species_code']==code]
    cam_ids={cid for r in cam_sources if r[kind+'_model_id']==name for cid in r['crop_ids']}
    if kind=='random':crops=[r for r in crops if r['crop_id'] in cam_ids]
    if smoke:crops=crops[:8]
    source_meta={r['source_id']:r for r in all_sources}
    saved={r['crop_id']:r for r in old_predictions if r['species_code']==code and r['fold']==name[3:]}
    batches=32;acc={};cam_meta=[];cam_maps=[];spare_maps={};spare_preds={};max_saved_delta=0.;max_forward_delta=0.
    grad_check=None
    @tf.function(input_signature=[tf.TensorSpec((None,224,224,3),tf.float32)])
    def forward(x):return part(x,training=False)
    for first in range(0,len(crops),batches):
        guard();batch=crops[first:first+batches]
        for r in batch:assert sha(r['crop_path'])==r['crop_png_sha256']
        x=np.stack([np.asarray(Image.open(r['crop_path']).convert('RGB'),np.float32) for r in batch])
        feats,p,act=[a.numpy() for a in forward(x)]
        logits=feats@kernel+bias
        soft=tf.nn.softmax(logits).numpy();delta=float(np.max(np.abs(soft-p)));max_forward_delta=max(max_forward_delta,delta)
        np.testing.assert_allclose(soft,p,atol=2e-5,rtol=2e-4)
        assert np.isfinite(feats).all() and np.isfinite(act).all()
        if grad_check is None:grad_check=validate_gradient(tf,act,dense)
        maps=cam_array(act,kernel)
        for r,f,prob,cam in zip(batch,feats,p,maps):
            if r['crop_id'] in saved:
                delta=float(np.max(np.abs(prob-np.asarray(saved[r['crop_id']]['probabilities']))));max_saved_delta=max(max_saved_delta,delta)
                np.testing.assert_allclose(prob,saved[r['crop_id']]['probabilities'],atol=2e-4,rtol=2e-4)
            sid=r['source_id']
            if sid not in acc:acc[sid]=[f.astype(np.float64),prob.astype(np.float64),1]
            else:acc[sid][0]+=f;acc[sid][1]+=prob;acc[sid][2]+=1
            if r['crop_id'] in cam_ids:
                row={k:r[k] for k in ['crop_id','source_id','species_code','group','place','date','label','label_index','view']}
                row.update(prediction_index=int(prob.argmax()),probabilities=prob.astype(float).tolist(),
                           map_zero_by_class=[bool(cam[:,:,c].max()==0) for c in range(3)])
                cam_meta.append(row);cam_maps.append(cam);spare_maps[r['crop_id']]=cam;spare_preds[r['crop_id']]=int(prob.argmax())
        if first==0 or (first//batches)%10==0:
            status('BC',state='extracting',kind=kind,model=name,crops_done=min(first+batches,len(crops)),crops_total=len(crops),elapsed_seconds=round(time.monotonic()-start,1))
    info={'kind':kind,'model_id':name,'model_sha256':actual,'input_count':len(crops),'gap_layer':gap.name,
          'spatial_tensor':str(gap.input),'feature_dimension':int(kernel.shape[0]),'cam_shape':list(act.shape[1:3]),
          'gradcam_method':'Exact analytic Grad-CAM at last spatial activation (GAP + linear Dense), verified against TensorFlow GradientTape for all three logits',
          'gradient_check_max_abs_errors':grad_check,'max_forward_softmax_difference':max_forward_delta,'max_saved_test_probability_difference':max_saved_delta,
          'tensorflow':tf.__version__,'devices':[d.name for d in tf.config.list_physical_devices()],
          'elapsed_seconds':time.monotonic()-start}
    if smoke:save(ROOT/'execution/smoke_check.json',info);status('BC',state='smoke_passed',**info);return
    sid_order=sorted(acc)
    if kind=='holdout':
        features=np.stack([acc[s][0]/acc[s][2] for s in sid_order]).astype(np.float32)
        probabilities=np.stack([acc[s][1]/acc[s][2] for s in sid_order]).astype(np.float32)
        np.savez_compressed(out/'source_features.npz',source_ids=np.array(sid_order),features=features,probabilities=probabilities)
        save_rows(out/'source_metadata.jsonl',[{k:source_meta[s][k] for k in ['source_id','species_code','plant_name','group','place','date','view','label','label_index','development_role']} for s in sid_order])
    np.savez_compressed(out/'cams.npz',crop_ids=np.array([r['crop_id'] for r in cam_meta]),maps=np.stack(cam_maps))
    save_rows(out/'cam_metadata.jsonl',cam_meta)
    sr=sanity(tf,model,[r for r in crops if r['crop_id'] in cam_ids],spare_maps,spare_preds)
    save(out/'sanity_checks.json',sr)
    info.update(elapsed_seconds=time.monotonic()-start,source_photos=len(sid_order),cam_crops=len(cam_meta),sanity_comparisons=len(sr),
        output_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    save(out/'completed.json',info);status('BC',state='model_complete',kind=kind,model=name,seconds=round(info['elapsed_seconds'],1))
    del model,part;tf.keras.backend.clear_session();gc.collect()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['all','holdout','random'],default='all');ap.add_argument('--smoke',action='store_true');ap.add_argument('--model');ap.add_argument('--queue',action='store_true');ap.add_argument('--occlusion-queue',action='store_true');ap.add_argument('--finish-after-queue',action='store_true');a=ap.parse_args()
    inv=verify_design()
    entries=[e for e in inv['comparison_models'] if (a.kind=='all' or e['kind']==a.kind) and (not a.model or e['model_id']==a.model)]
    if a.finish_after_queue:
        import subprocess,sys
        mlpython=str(POST/'PlantCLEF_Evaluation_20261111/.venv/bin/python')
        while sum((ROOT/'BC_models'/e['kind']/e['model_id']/'completed.json').exists() for e in inv['comparison_models'])<60:
            guard()
            latest=json.loads((ROOT/'execution/BC_status.json').read_text())
            if latest.get('state')=='failed':raise RuntimeError('Comparison extraction failed; resume it before finishing')
            time.sleep(20)
        for stage,cmd in [
            ('original_cams',[mlpython,'-u',str(ROOT/'analyze_original_cams.py'),'--queue']),
            ('geometry',[mlpython,'-u',str(ROOT/'analyze_geometry.py')]),
            ('annotation_occlusion',[sys.executable,'-u',__file__,'--occlusion-queue']),
            ('probability_figures',[mlpython,'-u',str(ROOT/'analyze_probabilities.py')]),
            ('report',[mlpython,'-u',str(ROOT/'build_results.py')])]:
            guard();status('pipeline',state='starting',step=stage)
            with (ROOT/'execution'/('pipeline_'+stage+'.log')).open('a') as log:
                rc=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError(f'Analysis step {stage} failed ({rc})')
            status('pipeline',state='step_complete',step=stage)
        status('pipeline',state='complete_for_available_annotations');return
    if a.occlusion_queue:
        import subprocess,sys
        entries=entries+[{'kind':'original','model_id':f'{i:02d}_original'} for i in range(1,16)]
        for e in entries:
            if (ROOT/'D_annotation_occlusion/models'/e['kind']/e['model_id']/'completed.json').exists():continue
            guard();status('D_queue',state='starting',**{k:e[k] for k in ['kind','model_id']})
            with (ROOT/'execution'/('D_'+e['kind']+'_'+e['model_id']+'.log')).open('a') as f:
                python=str(POST/'PlantCLEF_Evaluation_20261111/.venv/bin/python') if e['kind']=='original' else sys.executable
                rc=subprocess.call([python,'-u',str(ROOT/'run_annotation_occlusion.py'),'--kind',e['kind'],'--model',e['model_id']],stdout=f,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError(f'Occlusion {e["model_id"]} failed: {rc}')
        status('D_queue',state='complete',models=len(entries));return
    if a.queue:
        import subprocess,sys
        for e in entries:
            if (ROOT/'BC_models'/e['kind']/e['model_id']/'completed.json').exists():continue
            guard();log=ROOT/'execution'/(e['kind']+'_'+e['model_id']+'.log')
            status('queue',state='starting',kind=e['kind'],model=e['model_id'])
            with log.open('a') as f:
                rc=subprocess.call([sys.executable,'-u',__file__,'--kind',e['kind'],'--model',e['model_id']],stdout=f,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError(f'Model subprocess {e["model_id"]} failed: {rc}; {log}')
        status('queue',state='complete',models=len(entries));return
    tf=configure_tf()
    sources=rows(DATA/'manifests/prepared_sources.jsonl');crops=rows(DATA/'manifests/crops.jsonl');cam=rows(ROOT/'cam_sample_manifest.jsonl')
    preds={k:rows(SUITE/s/'results/all_crop_predictions.jsonl') for k,s in [('holdout','02_environment_holdout'),('random','03_image_random_control')]}
    if a.smoke:entries=entries[:1]
    for e in entries:run_one(tf,e,sources,crops,cam,preds[e['kind']],a.smoke)
    status('BC',state='smoke_complete' if a.smoke else 'complete',models=len(entries))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        if isinstance(e,SystemExit) and e.code==75:status('BC',state='paused')
        else:status('BC',state='failed',error=repr(e),traceback=traceback.format_exc())
        raise
