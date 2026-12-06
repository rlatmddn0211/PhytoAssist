from runtime_common import *
import numpy as np, argparse, traceback
from PIL import Image
from collections import defaultdict
from extract_features_cams import extractor

def equal_mask(region,budget,key):
    if budget is None:return None
    coords=np.argwhere(region);seed=int(hashlib.sha256(key.encode()).hexdigest()[:12],16)
    rng=np.random.default_rng(seed);center=coords[rng.integers(len(coords))]
    dist=((coords-center)**2).sum(1)+rng.uniform(0,.01,len(coords))
    selected=coords[np.argsort(dist,kind='stable')[:budget]]
    mask=np.zeros(region.shape,bool);mask[selected[:,0],selected[:,1]]=True
    assert mask.sum()==budget
    return mask

def load_original(tf,entry):
    loaded=tf.saved_model.load(entry['path']);fn=loaded.signatures['serving_default'];key=next(iter(fn.structured_input_signature[1]))
    base=tf.keras.applications.MobileNetV3Large(input_shape=(224,224,3),include_top=False,weights=None,include_preprocessing=True)
    x=tf.keras.layers.GlobalAveragePooling2D()(base.output);x=tf.keras.layers.Dropout(.4)(x)
    model=tf.keras.Model(base.input,tf.keras.layers.Dense(3,activation='softmax')(x))
    values=[v.numpy() for v in loaded.variables if 'seed_generator' not in v.name]
    assert len(values)==len(model.weights)
    for v,w in zip(values,model.weights):assert tuple(v.shape)==tuple(w.shape)
    model.set_weights(values)
    return model,loaded,fn,key

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['holdout','random','original'],required=True);ap.add_argument('--model',required=True);a=ap.parse_args()
    guard();inv=verify_design();tf=configure_tf()
    try:
        import cv2
    except ModuleNotFoundError:
        # Reuse the already installed OpenCV wheel; avoid duplicating it on disk.
        import sys
        sys.path.append(str(POST/'PlantCLEF_Evaluation_20261111/.venv/lib/python3.12/site-packages'))
        import cv2
    root=ROOT/'D_annotation_occlusion';dest=root/'models'/a.kind/a.model;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'completed.json').exists():return
    t=time.monotonic();code=a.model[:2]
    candidates=rows(root/'mask_manifest.jsonl')
    selected=[r for r in candidates if (r['species_code']==code if a.kind=='original' else r[a.kind+'_model_id']==a.model)]
    if a.kind=='original':
        e=next(e for e in inv['original_exports'] if e['name']==selected[0]['plant_name'])
        assert (ROOT/'BC_models/original'/a.model/'completed.json').exists()
        model,loaded,fn,key=load_original(tf,e)
    else:
        e=next(e for e in inv['comparison_models'] if e['kind']==a.kind and e['model_id']==a.model)
        assert sha(e['path'])==e['recorded_sha256'];model=tf.keras.models.load_model(e['path'],compile=False)
    _,gap,dense=extractor(tf,model);part=tf.keras.Model(model.inputs,[gap.output,model.output]);kernel,bias=dense.get_weights()
    means=json.loads((root/'source_validation_rgb.json').read_text())
    images=[];meta=[];coverage=[];overlaps=[]
    camdir=ROOT/'BC_models'/a.kind/a.model
    cz=np.load(camdir/'cams.npz');cms={cid:cm for cid,cm in zip(cz['crop_ids'].tolist(),cz['maps'])};cmmeta={r['crop_id']:r for r in rows(camdir/'cam_metadata.jsonl')}
    for r in selected:
        assert sha(r['mask_path'])==r['mask_sha256']
        x=np.asarray(Image.open(r['crop_path']).convert('RGB'),np.float32);mask=np.asarray(Image.open(r['mask_path']))>0
        source_env=r['holdout_model_id'][3:].split('_to_')[0]
        mean=np.array(means[code+'_'+source_env]['rgb'],np.float32)
        blur=cv2.GaussianBlur(x,(73,73),12,borderType=cv2.BORDER_REFLECT_101)
        budget=r['equal_area_pixels']
        masks={'annotation':mask,'complement':~mask,
            'equal_annotation':equal_mask(mask,budget,r['crop_id']+'|in'),
            'equal_complement':equal_mask(~mask,budget,r['crop_id']+'|out'),
            'equal_random':equal_mask(np.ones_like(mask),budget,r['crop_id']+'|random')}
        for region,m in [('original',None),*masks.items()]:
            if region!='original' and m is None:continue
            for fill in (['none'] if region=='original' else ['mean','blur']):
                y=x.copy()
                if region!='original':y[m]=mean if fill=='mean' else blur[m]
                images.append(y);meta.append({'crop_id':r['crop_id'],'source_id':r['source_id'],'species_code':code,'group':r['group'],'place':r['place'],
                    'label_index':r['label_index'],'condition':region+'_'+fill,'masked_pixels':0 if m is None else int(m.sum())})
        coverage.append({'crop_id':r['crop_id'],'equal_area_available':budget is not None,'annotated_area_fraction':float(mask.mean())})
        for target,c in [('predicted',cmmeta[r['crop_id']]['prediction_index']),('reference',r['label_index'])]:
            coarse=cms[r['crop_id']][:,:,c];up=cv2.resize(coarse,(224,224),interpolation=cv2.INTER_LINEAR);total=float(up.sum())
            mass=float(up[mask].sum()/total) if total>0 else None;area=float(mask.mean())
            overlaps.append({'crop_id':r['crop_id'],'source_id':r['source_id'],'species_code':code,'group':r['group'],'target':target,
                'target_index':c,'zero_map':total==0,'annotated_area_fraction':area,'cam_mass_in_annotation':mass,
                'area_enrichment':mass/area if mass is not None and area>0 else None})
    scores=[];max_parity=0.
    @tf.function(input_signature=[tf.TensorSpec((None,224,224,3),tf.float32)])
    def forward(x):return part(x,training=False)
    for first in range(0,len(images),32):
        guard();x=np.stack(images[first:first+32]);features,prob=[v.numpy() for v in forward(x)];logits=features@kernel+bias
        np.testing.assert_allclose(tf.nn.softmax(logits).numpy(),prob,atol=2e-5,rtol=2e-4)
        if a.kind=='original':
            exact=next(iter(fn(**{key:tf.constant(x)}).values())).numpy()
            max_parity=max(max_parity,float(np.max(np.abs(exact-prob))));np.testing.assert_allclose(exact,prob,atol=2e-5,rtol=2e-4)
        for row,p,l in zip(meta[first:first+32],prob,logits):scores.append({**row,'probabilities':p.astype(float).tolist(),'logits':l.astype(float).tolist(),'prediction_index':int(p.argmax())})
    baseline={r['crop_id']:r for r in scores if r['condition']=='original_none'}
    for cid,r in baseline.items():np.testing.assert_allclose(r['probabilities'],cmmeta[cid]['probabilities'],atol=2e-4,rtol=2e-4)
    for r in scores:
        b=baseline[r['crop_id']];y=r['label_index'];p=np.array(r['probabilities']);bp=np.array(b['probabilities']);c=b['prediction_index']
        r.update(reference_probability_margin=float(p[y]-np.max(np.delete(p,y))),
                 reference_margin_change=float(p[y]-np.max(np.delete(p,y))-(bp[y]-np.max(np.delete(bp,y)))),
                 fixed_baseline_prediction_logit_change=r['logits'][c]-b['logits'][c],prediction_changed=r['prediction_index']!=c)
    save_rows(dest/'crop_predictions.jsonl',scores);save_rows(dest/'cam_overlap.jsonl',overlaps)
    save(dest/'coverage.json',coverage)
    save(dest/'completed.json',{'status':'complete_annotation_region_supplement','kind':a.kind,'model_id':a.model,'crop_count':len(selected),
         'inference_count':len(scores),'max_original_export_parity_difference':max_parity if a.kind=='original' else None,
         'pure_background_experiment':False,'elapsed_seconds':time.monotonic()-t,'output_hashes':{p.name:sha(p) for p in dest.iterdir() if p.is_file()}})
    status('D',state='model_complete',kind=a.kind,model=a.model,crops=len(selected),inferences=len(scores),seconds=round(time.monotonic()-t,1))

if __name__=='__main__':
    try:main()
    except BaseException as e:status('D',state='failed',error=repr(e),traceback=traceback.format_exc());raise
