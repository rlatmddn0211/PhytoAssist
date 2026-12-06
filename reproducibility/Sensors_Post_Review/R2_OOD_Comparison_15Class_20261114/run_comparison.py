"""Paired post-hoc rejection comparison with a separately frozen calibration set.

Run calibration first. Test mode requires its saved, hashed method settings.
No weight updates, test selection changes or test-time parameter search occur.
"""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
POST=HERE.parent
OLD=POST/'PlantCLEF_Evaluation_20261111'
ORIGINAL_RUN=OLD/'results/pipeline_20261111T080314_389738Z'
MODEL=OLD/'model/mobilenet_plant_classifier_final_v2'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('YOLO_CONFIG_DIR',str(HERE/'.cache/Ultralytics'))
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(HERE/'.cache'))

import argparse, hashlib, json, sys, time, platform, importlib.metadata
from datetime import datetime,timezone
import numpy as np
from PIL import Image
from scipy.special import softmax, logsumexp
from sklearn.metrics import roc_auc_score

sys.path.insert(0,str(OLD/'tools'))
from evaluate_detection_pipeline import select_crop

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def save(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def jsonl(path,rows):
    with path.open('w') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def validate_frozen():
    protocol=json.loads((HERE/'frozen_protocol.json').read_text())
    assert sha(OLD/'evaluation_manifest.json')==protocol['test']['manifest_sha256']
    assert sha(HERE/'calibration_manifest.json')==protocol['calibration']['manifest_sha256']
    assert sha(OLD/'model_provenance.json')==protocol['model_provenance_sha256']
    assert sha(OLD/'pipeline_protocol.json')==protocol['pipeline_protocol_sha256']
    provenance=json.loads((OLD/'model_provenance.json').read_text())
    for name,h in provenance['model_file_hashes'].items():
        assert sha(MODEL/name)==h, name
    pipeline=json.loads((OLD/'pipeline_protocol.json').read_text())
    assert sha(OLD/pipeline['detector']['relative_model_path'])==pipeline['detector']['sha256']
    return protocol,provenance,pipeline

def calibration_inputs(pipeline):
    import cv2, torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    manifest=json.loads((HERE/'calibration_manifest.json').read_text())
    root=Path(manifest['root_directory'])
    cache=HERE/'calibration_inputs';cache.mkdir(exist_ok=True)
    # Reuse is permitted only after the recorded source/model/protocol checks.
    meta=cache/'records.jsonl'
    if meta.exists():
        rows=[json.loads(s) for s in meta.read_text().splitlines()]
        assert [r['id'] for r in rows]==[r['id'] for r in manifest['records']]
        arrays=[]
        for r in rows:
            assert sha(root/r['image_path'])==r['sha256']
            with Image.open(cache/(r['id']+'.png')) as im:
                rgb=np.asarray(im.convert('RGB'))
            assert hashlib.sha256(rgb.tobytes()).hexdigest()==r['classifier_rgb_uint8_sha256']
            arrays.append(rgb)
        return rows,np.stack(arrays)
    detector=YOLO(str(OLD/pipeline['detector']['relative_model_path']))
    assert detector.names=={0:'plant'}
    rows=[]; arrays=[]
    for i,r in enumerate(manifest['records']):
        path=root/r['image_path'];assert sha(path)==r['sha256']
        frame=cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
        assert frame is not None, r['id']
        result=detector.predict(source=frame,imgsz=640,conf=.25,iou=.7,max_det=300,
            rect=True,half=False,augment=False,agnostic_nms=False,classes=None,device='cpu',
            save=False,save_txt=False,verbose=False)[0]
        crop,info=select_crop(frame,result)
        rgb=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),(299,299),interpolation=cv2.INTER_LINEAR)
        Image.fromarray(rgb).save(cache/(r['id']+'.png'))
        info['classifier_rgb_uint8_sha256']=hashlib.sha256(rgb.tobytes()).hexdigest()
        rows.append({**r,**info});arrays.append(rgb)
        if (i+1)%40==0 or i+1==len(manifest['records']):
            print(f'Calibration detection/cropping {i+1}/{len(manifest["records"])}',flush=True)
    jsonl(meta,rows)
    return rows,np.stack(arrays)

def test_inputs():
    manifest=json.loads((OLD/'evaluation_manifest.json').read_text())
    root=Path(manifest['root_directory'])
    rows=[json.loads(s) for s in (ORIGINAL_RUN/'predictions.jsonl').read_text().splitlines()]
    assert [r['id'] for r in rows]==[r['id'] for r in manifest['records']]
    arrays=[]
    for r in rows:
        assert sha(root/r['image_path'])==r['sha256']
        with Image.open(ORIGINAL_RUN/r['classifier_input_path']) as im:
            rgb=np.asarray(im.convert('RGB'))
        assert hashlib.sha256(rgb.tobytes()).hexdigest()==r['classifier_rgb_uint8_sha256']
        arrays.append(rgb)
    return rows,np.stack(arrays)

def model_functions():
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    assert tf.__version__=='2.19.0'
    tf.config.set_visible_devices([],'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model=tf.saved_model.load(str(MODEL));infer=model.signatures['serving_default']
    frozen=convert_variables_to_constants_v2(infer)
    ops=[op for op in frozen.graph.get_operations() if op.type=='Softmax']
    assert len(ops)==1
    graph_def=frozen.graph.as_graph_def()
    wrap=tf.compat.v1.wrap_function(lambda:tf.graph_util.import_graph_def(graph_def,name=''),[])
    raw=wrap.prune(feeds=wrap.graph.get_tensor_by_name(frozen.inputs[0].name),
                   fetches=wrap.graph.get_tensor_by_name(ops[0].inputs[0].name))
    spec=tf.TensorSpec([None,299,299,3],tf.float32)
    @tf.function(input_signature=[spec])
    def logits(x): return raw(x)
    @tf.function(input_signature=[spec,tf.TensorSpec([],tf.float64),tf.TensorSpec([None],tf.int32)])
    def gradient_sign(x,t,labels):
        with tf.GradientTape() as tape:
            tape.watch(x)
            z=tf.cast(raw(x),tf.float64)
            loss=tf.reduce_sum(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels,logits=z/t))
        gradient=tape.gradient(loss,x)
        tf.debugging.assert_all_finite(gradient,'Non-finite ODIN gradient')
        return tf.sign(gradient),tf.math.count_nonzero(gradient)
    return tf,infer,logits,gradient_sign

def original_scores(arrays,tf,infer,logits,batch):
    ps=[];zs=[];error=0.;start=time.monotonic()
    for a in range(0,len(arrays),batch):
        x=tf.constant(arrays[a:a+batch].astype(np.float32)/127.5-1)
        p=infer(keras_tensor_5=x)['output_0'].numpy()
        z=logits(x).numpy()
        e=float(np.max(np.abs(softmax(z.astype(np.float64),axis=1)-p)))
        error=max(error,e)
        assert np.allclose(softmax(z.astype(np.float64),axis=1),p,atol=1e-5,rtol=1e-5)
        assert np.array_equal(z.argmax(1),p.argmax(1))
        assert np.isfinite(z).all() and np.isfinite(p).all()
        ps.append(p);zs.append(z)
    return np.concatenate(ps),np.concatenate(zs),{'softmax_reproduction_max_abs_error':error,'elapsed_seconds':time.monotonic()-start}

def odin_scores(arrays,z,pred,T,epsilons,tf,logits,gradient_sign,batch,progress_prefix):
    n=len(arrays)
    scores={str(e):np.empty(n,dtype=np.float64) for e in epsilons}
    switches={str(e):np.empty(n,dtype=bool) for e in epsilons}
    nonzero=0; clipped=0;pixels=0;started=time.monotonic()
    for a in range(0,n,batch):
        b=min(n,a+batch)
        x=tf.constant(arrays[a:b].astype(np.float32)/127.5-1)
        if any(e>0 for e in epsilons):
            sign,nz=gradient_sign(x,tf.constant(float(T),tf.float64),tf.constant(pred[a:b],tf.int32))
            nonzero+=int(nz.numpy())
        for e in epsilons:
            if e==0: zp=z[a:b]
            else:
                perturbed=x-(2.0*e)*sign
                clipped+=int(tf.math.count_nonzero((perturbed < -1)|(perturbed>1)).numpy())
                pixels+=int(np.prod(perturbed.shape))
                zp=logits(tf.clip_by_value(perturbed,-1.,1.)).numpy()
            assert np.isfinite(zp).all()
            prob=softmax(zp.astype(np.float64)/T,axis=1)
            scores[str(e)][a:b]=prob.max(1)
            switches[str(e)][a:b]=zp.argmax(1)!=pred[a:b]
        if b%40==0 or b==n:
            print(f'{progress_prefix} T={T}: {b}/{n}',flush=True)
            save(HERE/'progress.json',{'stage':progress_prefix,'temperature':T,'completed':b,'total':n,'updated_at':now()})
    if any(e>0 for e in epsilons): assert nonzero>0
    return scores,switches,{'temperature':T,'gradient_nonzero_elements':nonzero,'elapsed_seconds':time.monotonic()-started,
                           'clipped_elements_across_perturbations':clipped,'perturbed_elements':pixels}

def choose_threshold(target,score):
    # Full unique-score grid, accept >= threshold; also include an all-reject point.
    thresholds=np.r_[np.nextafter(score.max(),np.inf),np.unique(score)]
    options=[]
    for threshold in thresholds:
        accepted=score>=threshold
        tp=int((accepted&target).sum());fp=int((accepted&~target).sum())
        if fp/int((~target).sum()) < .03:
            options.append((tp,-fp,float(threshold),fp))
    tp,_,threshold,fp=max(options)
    return {'threshold':threshold,'target_accepted':tp,'target_total':int(target.sum()),
            'nontarget_accepted':fp,'nontarget_total':int((~target).sum()),
            'target_acceptance':tp/int(target.sum()),'nontarget_false_acceptance':fp/int((~target).sum()),
            'rule':'max TAR subject to empirical FPR < 0.03; ties lower FPR then higher threshold'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['calibration','test']);args=parser.parse_args()
    protocol,provenance,pipeline=validate_frozen();protocol_hash=sha(HERE/'frozen_protocol.json')
    out=HERE/args.stage;out.mkdir(exist_ok=True)
    assert not (out/'completed.json').exists(), 'Stage already complete; do not rerun without a new version'
    started=now();timer=time.monotonic();batch=protocol['execution']['batch_size']
    if args.stage=='calibration': rows,arrays=calibration_inputs(pipeline)
    else:
        completed=json.loads((HERE/'calibration/completed.json').read_text())
        assert completed['frozen_protocol_sha256']==protocol_hash
        assert completed['settings_sha256']==sha(HERE/'calibration/selected_settings.json')
        selected=json.loads((HERE/'calibration/selected_settings.json').read_text())
        rows,arrays=test_inputs()
    print(f'{args.stage}: {len(rows)} fixed inputs; loading original classifier.',flush=True)
    tf,infer,logits,gradient_sign=model_functions()
    p,z,checks=original_scores(arrays,tf,infer,logits,batch)
    if args.stage=='test':
        oldp=np.load(ORIGINAL_RUN/'probabilities.npy')
        assert np.allclose(p,oldp,atol=1e-5,rtol=1e-5)
        assert np.array_equal(p.argmax(1),oldp.argmax(1))
        assert np.array_equal(p.max(1)>=.9475,oldp.max(1)>=.9475)
        checks['original_test_softmax_max_abs_error']=float(np.max(np.abs(p-oldp)))
        checks['original_test_argmax_and_fixed_threshold_decisions_unchanged']=True
        p=oldp # Preserve the exact original probabilities for the historical reference.
    pred=p.argmax(1);target=np.array([r['group']=='target' for r in rows])
    base={'msp':p.max(1).astype(np.float64),'energy':logsumexp(z.astype(np.float64),axis=1)}
    np.savez_compressed(out/'base_outputs.npz',probabilities=p,logits=z,**base)
    checks['all_images_retained']=len(rows)
    checks['fallback_count']=sum(r['fallback_used'] for r in rows)
    diagnostics=[]
    if args.stage=='calibration':
        grid=protocol['methods'][2];settings=[];score_columns={**base}
        for T in grid['temperature_grid']:
            scores,sw,diag=odin_scores(arrays,z,pred,T,grid['epsilon_grid_on_rgb_0_1'],tf,logits,gradient_sign,batch,'calibration')
            diagnostics.append(diag)
            for epsilon in grid['epsilon_grid_on_rgb_0_1']:
                key=f'odin_T{T}_eps{epsilon}'
                score_columns[key]=scores[str(epsilon)]
                settings.append({'temperature':T,'epsilon_rgb_0_1':epsilon,'column':key,
                    'auroc':float(roc_auc_score(target,scores[str(epsilon)])),
                    'argmax_changes':int(sw[str(epsilon)].sum())})
        # No test data or scores participate in any of these choices.
        best=sorted(settings,key=lambda s:(-s['auroc'],s['epsilon_rgb_0_1'],s['temperature']))[0]
        selected={'frozen_at_utc':now(),'frozen_protocol_sha256':protocol_hash,
            'calibration_manifest_sha256':sha(HERE/'calibration_manifest.json'),
            'msp':choose_threshold(target,base['msp']),
            'energy':{'temperature':1,**choose_threshold(target,base['energy'])},
            'odin':{**best,**choose_threshold(target,score_columns[best['column']])},
            'historical_msp_threshold':.9475,'test_scores_used':False}
        save(out/'odin_grid_metrics.json',settings)
        np.savez_compressed(out/'all_scores.npz',**score_columns)
        save(out/'selected_settings.json',selected)
        settings_hash=sha(out/'selected_settings.json')
        print('CALIBRATION SETTINGS FROZEN: '+json.dumps(selected,ensure_ascii=False),flush=True)
    else:
        T=selected['odin']['temperature'];e=selected['odin']['epsilon_rgb_0_1']
        scores,sw,diag=odin_scores(arrays,z,pred,T,[e],tf,logits,gradient_sign,batch,'test')
        diagnostics.append(diag)
        np.savez_compressed(out/'all_scores.npz',**base,odin=scores[str(e)],odin_argmax_changed=sw[str(e)])
        settings_hash=sha(HERE/'calibration/selected_settings.json')
        assert settings_hash==completed['settings_sha256']
        reportrows=[]
        for i,r in enumerate(rows):
            truth=r['true_class_index']
            d={k:r.get(k) for k in ['id','group','class_key','species','observation_key','fallback_used','fallback_reason']}
            d.update(true_class_index=truth,predicted_class_index=int(pred[i]),
                original_species_prediction_correct=bool(pred[i]==truth) if truth is not None else None,
                msp_score=float(base['msp'][i]),energy_score=float(base['energy'][i]),odin_score=float(scores[str(e)][i]),
                accepted_original_msp=bool(base['msp'][i]>=.9475),
                accepted_calibrated_msp=bool(base['msp'][i]>=selected['msp']['threshold']),
                accepted_energy=bool(base['energy'][i]>=selected['energy']['threshold']),
                accepted_odin=bool(scores[str(e)][i]>=selected['odin']['threshold']),
                odin_perturbed_argmax_changed=bool(sw[str(e)][i]))
            reportrows.append(d)
        jsonl(out/'per_image_scores_and_decisions.jsonl',reportrows)
    assert protocol_hash==sha(HERE/'frozen_protocol.json')
    validate_frozen() # Assert original model files and both manifests remain unchanged.
    save(out/'numerical_checks.json',checks)
    save(out/'odin_execution_diagnostics.json',diagnostics)
    save(out/'completed.json',{'started_at_utc':started,'completed_at_utc':now(),'elapsed_seconds':time.monotonic()-timer,
        'stage':args.stage,'count':len(rows),'frozen_protocol_sha256':protocol_hash,'settings_sha256':settings_hash,
        'script_sha256':sha(Path(__file__)),'model_file_hashes':provenance['model_file_hashes'],
        'python':sys.version,'platform':platform.platform(),'packages':{s:importlib.metadata.version(s) for s in ['tensorflow','numpy','scipy','scikit-learn','ultralytics','torch','pillow']},
        'weights_modified':False,'test_manifest_modified':False,'no_images_dropped_after_scoring':True})
    save(HERE/'progress.json',{'stage':args.stage,'status':'completed','count':len(rows),'updated_at':now()})
    print(f'{args.stage} completed in {time.monotonic()-timer:.1f} seconds',flush=True)

if __name__=='__main__':main()
