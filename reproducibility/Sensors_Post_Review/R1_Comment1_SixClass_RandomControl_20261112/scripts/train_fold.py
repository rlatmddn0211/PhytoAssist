"""Fit ONE fixed outer fold. This script never evaluates the outer test set."""
from common import (ROOT, LABELS, CODES, configure_tf, build_model, compile_stage,
                    training_generator, stamp, write_json, sha_file, read_jsonl)
from collections import Counter
import argparse
import json
import math
import os
import time
import traceback
import numpy as np
# Python 3.12 runtime may skip .pth startup hooks. Register the already-pinned
# setuptools distutils shim explicitly before TensorFlow imports it.
import setuptools

ap = argparse.ArgumentParser()
ap.add_argument('--species', choices=CODES, required=True)
ap.add_argument('--fold', choices=['A_to_B', 'B_to_A'], required=True)
ap.add_argument('--cpu', action='store_true')
args = ap.parse_args()
name = args.species + '_' + args.fold
out = ROOT / 'models' / name
out.mkdir(parents=True, exist_ok=True)
if (out / 'completed.json').exists():
    raise SystemExit('Completed fold exists; refusing to overwrite ' + name)
tf = configure_tf(args.cpu)
if not args.cpu:
    assert tf.config.list_physical_devices('GPU'), 'Expected Metal GPU is unavailable'
lock = json.loads((ROOT / 'run_lock.json').read_text())
assert args.cpu == lock['force_cpu']
for filename, digest in lock['implementation_sha256'].items():
    assert sha_file(ROOT / 'scripts' / filename) == digest, filename
assert sha_file(ROOT / 'manifests/crops.jsonl') == lock['crop_manifest_sha256']
all_rows = read_jsonl(ROOT / 'manifests/crops.jsonl')
train_partition = args.fold.split('_to_')[0]
train_rows = [r for r in all_rows if r['species_code'] == args.species
              and r['control_partition'] == train_partition and r['control_role'] == 'train']
val_rows = [r for r in all_rows if r['species_code'] == args.species
            and r['control_partition'] == train_partition and r['control_role'] == 'validation']
assert len(set(r['group'] for r in train_rows)) == 6
assert set(r['group'] for r in train_rows) == set(r['group'] for r in val_rows)
assert not set(r['source_id'] for r in train_rows) & set(r['source_id'] for r in val_rows)
for rows in [train_rows, val_rows]:
    assert set(r['label'] for r in rows) == set(LABELS)
    for r in rows:
        assert sha_file(r['crop_path']) == r['crop_png_sha256'], r['crop_id']
freq = Counter(r['label_index'] for r in train_rows)
weights = {int(c): len(train_rows) / (3 * n) for c, n in freq.items()}
started = time.monotonic()
record = {
    'name': name, 'species_code': args.species, 'fold': args.fold,
    'started_at_utc': stamp(), 'pid': os.getpid(), 'seed': 42,
    'matched_reference_fold': {'A_to_B':'L_to_B','B_to_A':'B_to_L'}[args.fold],
    'control_kind': 'source-image-random count-matched control',
    'class_order': LABELS, 'class_weight': weights,
    'n_train_crops': len(train_rows), 'n_validation_crops': len(val_rows),
    'train_crop_ids': [r['crop_id'] for r in train_rows],
    'validation_crop_ids': [r['crop_id'] for r in val_rows],
    'outer_test_inference_performed': False,
    'run_lock_sha256': sha_file(ROOT / 'run_lock.json'), 'stages': []}
write_json(out / 'started.json', record)

class Progress(tf.keras.callbacks.Callback):
    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        self.epoch = 0
        self.epoch_started = None
        self.last_write = 0
        self.log_path = out / (stage + '_epochs.jsonl')
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch + 1
        self.epoch_started = time.monotonic()
        self.update(0, logs)
    def update(self, batch, logs):
        now = time.monotonic()
        data = {'updated_at_utc': stamp(), 'name': name, 'stage': self.stage,
                'epoch': self.epoch, 'batch': batch,
                'batches_per_epoch': math.ceil(len(train_rows) / 32),
                'epoch_elapsed_seconds': now - self.epoch_started,
                'fold_elapsed_seconds': now - started,
                'development_metrics': {k: float(v) for k, v in (logs or {}).items()}}
        write_json(ROOT / 'logs/training_progress.json', data)
        self.last_write = now
    def on_train_batch_end(self, batch, logs=None):
        if logs and not np.isfinite(logs.get('loss', np.nan)):
            raise RuntimeError('Non-finite training loss: ' + repr(logs))
        if time.monotonic() - self.last_write >= 15:
            self.update(batch + 1, logs)
    def on_epoch_end(self, epoch, logs=None):
        if not all(np.isfinite(v) for v in (logs or {}).values()):
            raise RuntimeError('Non-finite epoch metric: ' + repr(logs))
        row = {'epoch': epoch + 1, 'elapsed_seconds': time.monotonic() - self.epoch_started,
               **{k: float(v) for k, v in (logs or {}).items()}}
        with self.log_path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        self.update(math.ceil(len(train_rows) / 32), logs)
        print('EPOCH', name, self.stage, json.dumps(row), flush=True)

try:
    train_gen = training_generator(tf, train_rows, augment=True)
    val_gen = training_generator(tf, val_rows, augment=False)
    assert train_gen.samples == len(train_rows) and val_gen.samples == len(val_rows)
    assert train_gen.class_indices == dict(zip(LABELS, range(3)))
    base, model = build_model(tf)
    record['model_parameters'] = model.count_params()
    record['backbone_layers'] = len(base.layers)
    (out / 'architecture.json').write_text(model.to_json())
    for stage in ['head', 'fine']:
        compile_stage(tf, base, model, stage)
        callback = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True)
        callbacks = [callback,
                     tf.keras.callbacks.ModelCheckpoint(
                         str(out / (stage + '_best.weights.h5')),
                         monitor='val_loss', save_best_only=True, save_weights_only=True),
                     tf.keras.callbacks.ReduceLROnPlateau(
                         monitor='val_loss', factor=.5, patience=3, verbose=0),
                     Progress(stage)]
        s = time.monotonic()
        h = model.fit(train_gen, validation_data=val_gen, epochs=15,
                      class_weight=weights, callbacks=callbacks, verbose=0)
        history = {k: [float(x) for x in v] for k, v in h.history.items()}
        best_epoch = int(np.argmin(history['val_loss'])) + 1
        stage_result = {
            'stage': stage, 'epochs_run': len(h.epoch),
            'best_validation_loss_epoch': best_epoch,
            'best_validation_loss': float(min(history['val_loss'])),
            'elapsed_seconds': time.monotonic() - s,
            'trainable_parameters': int(sum(np.prod(v.shape) for v in model.trainable_weights)),
            'trainable_layer_names': [l.name for l in base.layers if l.trainable],
            'history': history}
        record['stages'].append(stage_result)
        write_json(out / (stage + '_history.json'), stage_result)
        print('STAGE_COMPLETE', name, stage, len(h.epoch), flush=True)
    # The current in-memory model contains restored best fine-stage validation weights.
    # Checkpoint parity uses development examples only, never outer test examples.
    sample = val_gen[0][0][:4]
    reference = model(sample, training=False).numpy()
    model.load_weights(out / 'fine_best.weights.h5')
    np.testing.assert_allclose(model(sample, training=False).numpy(), reference,
                               atol=1e-5, rtol=1e-5)
    model.save(out / 'final.keras')
    reloaded = tf.keras.models.load_model(out / 'final.keras', compile=False)
    np.testing.assert_allclose(reloaded(sample, training=False).numpy(), reference,
                               atol=1e-5, rtol=1e-5)
    record.update({'completed_at_utc': stamp(), 'elapsed_seconds': time.monotonic() - started,
                   'model_sha256': sha_file(out / 'final.keras'),
                   'saved_model_development_prediction_parity': True,
                   'status': 'complete'})
    write_json(out / 'completed.json', record)
    print('FOLD_COMPLETE', name, record['elapsed_seconds'], flush=True)
except BaseException as exc:
    write_json(out / 'failed.json', {'at_utc': stamp(), 'error': repr(exc),
                                   'traceback': traceback.format_exc()})
    raise
