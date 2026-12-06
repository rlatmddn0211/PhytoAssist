from runtime_common import *
from extract_features_cams import extractor,cam_array,validate_gradient,sanity
import numpy as np, gc, traceback
from PIL import Image

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--code');ap.add_argument('--queue',action='store_true');args=ap.parse_args()
    inv=verify_design()
    if args.queue:
        import subprocess,sys
        for code in [f'{i:02d}' for i in range(1,16)]:
            if (ROOT/'BC_models/original'/(code+'_original')/'completed.json').exists():continue
            guard()
            with (ROOT/'execution'/('original_'+code+'.log')).open('a') as f:
                rc=subprocess.call([sys.executable,'-u',__file__,'--code',code],stdout=f,stderr=subprocess.STDOUT)
            if rc:raise RuntimeError(f'Original {code} failed: {rc}')
        status('C_original_queue',state='complete',models=15);return
    tf=configure_tf();tf.config.set_visible_devices([], 'GPU')
    samples=rows(ROOT/'cam_sample_manifest.jsonl');crop_lookup={r['crop_id']:r for r in rows(DATA/'manifests/crops.jsonl')}
    audit=json.loads((POST/'R1_Comment3_E2E_20261112/evidence/runtime_asset_audit.json').read_text())
    for spec in inv['original_exports']:
        selected=[r for r in samples if r['plant_name']==spec['name']];code=selected[0]['species_code'];name=code+'_original'
        if args.code and code!=args.code:continue
        dest=ROOT/'BC_models/original'/name;dest.mkdir(parents=True,exist_ok=True)
        if (dest/'completed.json').exists():continue
        guard();t=time.monotonic()
        record=next(r for r in audit['saved_models'] if r['name']==spec['name'])
        for rel,h in record['file_sha256'].items():assert sha(Path(spec['path'])/rel)==h
        loaded=tf.saved_model.load(spec['path']);fn=loaded.signatures['serving_default'];key=next(iter(fn.structured_input_signature[1]))
        vars=[v for v in loaded.variables if 'seed_generator' not in v.name]
        tf.keras.backend.clear_session()
        base=tf.keras.applications.MobileNetV3Large(input_shape=(224,224,3),include_top=False,weights=None,include_preprocessing=True)
        x=tf.keras.layers.GlobalAveragePooling2D()(base.output);x=tf.keras.layers.Dropout(.4)(x)
        model=tf.keras.Model(base.input,tf.keras.layers.Dense(3,activation='softmax')(x))
        assert len(vars)==len(model.weights)
        for a,b in zip(vars,model.weights):assert tuple(a.shape)==tuple(b.shape),(a.name,b.path)
        name_differences=[(a.name,b.path) for a,b in zip(vars,model.weights) if a.name.split(':')[0]!=b.path]
        model.set_weights([v.numpy() for v in vars])
        part,gap,dense=extractor(tf,model);kernel,bias=dense.get_weights()
        rr=[crop_lookup[cid] for r in selected for cid in r['crop_ids']]
        meta=[];maps=[];max_delta=0.;gc_check=None;spare={};preds={}
        for first in range(0,len(rr),16):
            guard();batch=rr[first:first+16]
            for r in batch:assert sha(r['crop_path'])==r['crop_png_sha256']
            a=np.stack([np.asarray(Image.open(r['crop_path']).convert('RGB'),np.float32) for r in batch])
            original=next(iter(fn(**{key:tf.constant(a)}).values())).numpy()
            f,p,acts=[v.numpy() for v in part(a,training=False)]
            difference=float(np.max(np.abs(original-p)));max_delta=max(max_delta,difference)
            np.testing.assert_allclose(original,p,atol=2e-5,rtol=2e-4)
            np.testing.assert_allclose(tf.nn.softmax(f@kernel+bias).numpy(),original,atol=2e-5,rtol=2e-4)
            if gc_check is None:gc_check=validate_gradient(tf,acts,dense)
            cm=cam_array(acts,kernel)
            for r,p,m in zip(batch,original,cm):
                row={k:r[k] for k in ['crop_id','source_id','species_code','group','place','date','label','label_index','view']}
                row.update(prediction_index=int(p.argmax()),probabilities=p.astype(float).tolist(),map_zero_by_class=[bool(m[:,:,c].max()==0) for c in range(3)])
                meta.append(row);maps.append(m);spare[r['crop_id']]=m;preds[r['crop_id']]=int(p.argmax())
        np.savez_compressed(dest/'cams.npz',crop_ids=np.array([r['crop_id'] for r in meta]),maps=np.stack(maps));save_rows(dest/'cam_metadata.jsonl',meta)
        save(dest/'sanity_checks.json',sanity(tf,model,rr,spare,preds))
        save(dest/'completed.json',{'model_id':name,'export_name':spec['name'],'original_export':spec['path'],
             'status':'forward_parity_verified_on_all_selected_crops','cam_crops':len(meta),'gradient_max_abs_errors':gc_check,
             'max_original_output_difference':max_delta,'variable_count_excluding_dropout_seed':len(vars),
             'weight_name_differences':name_differences,'reconstruction':'same architecture with original exported variable values; no retraining',
             'class_mapping':'recovered training-code order used in prior E2E evaluation; no remapping selected from current labels',
             'elapsed_seconds':time.monotonic()-t,'output_hashes':{p.name:sha(p) for p in dest.iterdir() if p.is_file()}})
        status('C_original',state='model_complete',model=name,max_output_difference=max_delta,crops=len(meta),seconds=round(time.monotonic()-t,1))
        del loaded,model,part,base;tf.keras.backend.clear_session();gc.collect()
    status('C_original',state='complete',models=15)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        status('C_original',state='failed',error=repr(e),traceback=traceback.format_exc());raise
