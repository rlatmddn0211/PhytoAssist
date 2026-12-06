"""Same six-species training recipe; resumable in memory and by completed fold."""
from classification_inputs import *
import argparse, sys, time, math, traceback, signal, fcntl
import numpy as np
sys.path.insert(0,str(OLD_LOEO/'scripts'))
import common as original

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=STAGES,required=True)
    ap.add_argument('--code',choices=NEW_CODES,required=True);ap.add_argument('--fold',required=True);a=ap.parse_args()
    assert a.fold in FOLDS[a.kind]
    stage=STAGES[a.kind];name=a.code+'_'+a.fold;out=ROOT/stage/'models'/name
    out.mkdir(parents=True,exist_ok=True)
    guard=(out/'process.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'completed.json').exists():
        done=json.loads((out/'completed.json').read_text());assert sha(out/'final.keras')==done['model_sha256'];return
    check_pause(stage,current_fold=name);check_space(0.9);install_pause_signal()
    lock=assert_frozen(a.kind)
    assert sha(OLD_LOEO/'scripts/common.py')==lock['original_common_sha256']
    # Each interrupted process gets a separate attempt directory; never overwrite its log.
    attempt=out/'attempts'/str(time.time_ns());attempt.mkdir(parents=True)
    _,crops=sources_and_crops(a.kind)
    tr=select(crops,a.kind,a.code,a.fold,'train');va=select(crops,a.kind,a.code,a.fold,'validation')
    assert not {r['source_id'] for r in tr}&{r['source_id'] for r in va}
    for rr in [tr,va]:
        assert set(r['label'] for r in rr)==set(LABELS)
        for r in rr:assert sha(r['crop_path'])==r['crop_png_sha256']
    freq=Counter(r['label_index'] for r in tr);weights={int(c):len(tr)/(3*n) for c,n in freq.items()}
    tf=original.configure_tf(False);assert tf.config.list_physical_devices('GPU')
    started=time.monotonic()
    record={'name':name,'kind':a.kind,'species_code':a.code,'fold':a.fold,'seed':42,'pid':os.getpid(),
            'started_at_utc':stamp(),'class_order':LABELS,'class_weight':weights,'n_train_crops':len(tr),
            'n_validation_crops':len(va),'train_crop_ids':[r['crop_id'] for r in tr],
            'validation_crop_ids':[r['crop_id'] for r in va],'stages':[],
            'run_lock_sha256':sha(ROOT/stage/'run_lock.json'),'outer_test_inference_performed':False,
            'attempt_path':str(attempt)}
    write(attempt/'started.json',record);write(out/'active_attempt.json',{'path':str(attempt),'pid':os.getpid()})
    class Progress(tf.keras.callbacks.Callback):
        def __init__(self,training_stage):
            super().__init__();self.s=training_stage;self.epoch=0;self.t=0;self.last=0
        def state(self,batch,logs,state='training'):
            return progress(stage,state,current_fold=name,training_stage=self.s,epoch=self.epoch,
                            batch=batch,batches_per_epoch=math.ceil(len(tr)/32),
                            metrics={k:float(v) for k,v in (logs or {}).items()},
                            fold_elapsed_seconds=time.monotonic()-started)
        def pause_if_requested(self,batch,logs):
            if PAUSE.exists():
                info=self.state(batch,logs,'paused_in_memory')
                info.update(mechanism='SIGSTOP/SIGCONT; live optimizer, random state and generator retained',attempt_path=str(attempt))
                write(ROOT/'live_pause.json',info)
                print('PAUSED_IN_MEMORY',name,self.s,self.epoch,batch,flush=True)
                while PAUSE.exists():os.kill(os.getpid(),signal.SIGSTOP)
                write(attempt/f'resumed_{time.time_ns()}.json',{'resumed_utc':stamp(),**info})
                self.state(batch,logs)
                print('RESUMED_IN_MEMORY',name,flush=True)
        def on_epoch_begin(self,epoch,logs=None):
            self.epoch=epoch+1;self.t=time.monotonic();self.state(0,logs);self.pause_if_requested(0,logs)
        def on_train_batch_end(self,batch,logs=None):
            if logs and not np.isfinite(logs.get('loss',np.nan)):raise RuntimeError('Non-finite loss')
            self.pause_if_requested(batch+1,logs)
            if time.monotonic()-self.last>=15:self.state(batch+1,logs);self.last=time.monotonic()
        def on_epoch_end(self,epoch,logs=None):
            if not all(np.isfinite(v) for v in (logs or {}).values()):raise RuntimeError('Non-finite epoch metric')
            row={'epoch':epoch+1,'elapsed_seconds':time.monotonic()-self.t,**{k:float(v) for k,v in logs.items()}}
            with (attempt/(self.s+'_epochs.jsonl')).open('a') as f:f.write(json.dumps(row)+'\n');f.flush()
            self.state(math.ceil(len(tr)/32),logs)
            print('EPOCH',name,self.s,json.dumps(row),flush=True)
            check_space(0.75)
    try:
        tg=original.training_generator(tf,tr,True);vg=original.training_generator(tf,va,False)
        base,model=original.build_model(tf)
        record.update(model_parameters=model.count_params(),backbone_layers=len(base.layers))
        (attempt/'architecture.json').write_text(model.to_json())
        for s in ['head','fine']:
            original.compile_stage(tf,base,model,s)
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True),
                       tf.keras.callbacks.ModelCheckpoint(str(attempt/(s+'_best.weights.h5')),monitor='val_loss',save_best_only=True,save_weights_only=True),
                       tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=3,verbose=0),Progress(s)]
            t=time.monotonic();h=model.fit(tg,validation_data=vg,epochs=15,class_weight=weights,callbacks=callbacks,verbose=0)
            history={k:[float(x) for x in v] for k,v in h.history.items()}
            sr={'stage':s,'epochs_run':len(h.epoch),'best_validation_loss_epoch':int(np.argmin(history['val_loss']))+1,
                'best_validation_loss':float(min(history['val_loss'])),'elapsed_seconds':time.monotonic()-t,
                'trainable_parameters':int(sum(np.prod(v.shape) for v in model.trainable_weights)),
                'trainable_layer_names':[l.name for l in base.layers if l.trainable],'history':history}
            record['stages'].append(sr);write(attempt/(s+'_history.json'),sr)
            print('STAGE_COMPLETE',name,s,len(h.epoch),flush=True)
        sample=vg[0][0][:4];reference=model(sample,training=False).numpy()
        model.load_weights(attempt/'fine_best.weights.h5')
        np.testing.assert_allclose(model(sample,training=False).numpy(),reference,atol=1e-5,rtol=1e-5)
        # Save identical inference weights without optimizer slots to limit local disk use.
        inference=tf.keras.models.clone_model(model);inference.set_weights(model.get_weights())
        inference.save(out/'final.tmp.keras')
        reloaded=tf.keras.models.load_model(out/'final.tmp.keras',compile=False)
        np.testing.assert_allclose(reloaded(sample,training=False).numpy(),reference,atol=1e-5,rtol=1e-5)
        (out/'final.tmp.keras').replace(out/'final.keras')
        record.update(completed_at_utc=stamp(),elapsed_seconds=time.monotonic()-started,
                      model_sha256=sha(out/'final.keras'),saved_model_development_prediction_parity=True,status='complete',
                      final_model_contains_optimizer=False)
        write(out/'completed.json',record)
        # Only this run's redundant stage checkpoints; final model already verified.
        for p in [attempt/'head_best.weights.h5',attempt/'fine_best.weights.h5']:
            if p.exists():p.unlink()
        print('FOLD_COMPLETE',name,record['elapsed_seconds'],flush=True)
    except BaseException as exc:
        write(attempt/'failed.json',{'utc':stamp(),'error':repr(exc),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
