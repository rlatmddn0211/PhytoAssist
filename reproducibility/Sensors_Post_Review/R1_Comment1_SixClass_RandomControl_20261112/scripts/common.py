"""Shared, fixed implementation of the recovered moisture-training recipe."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ['KERAS_HOME'] = str(ROOT / '.cache/keras')
os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(ROOT / '.cache/xdg')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '4')
LABELS = ['normal', 'overwatered', 'underwatered']
CODES = ['03', '08', '10', '13', '14', '15']

def stamp():
    return datetime.now(timezone.utc).isoformat()

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]

def configure_tf(cpu=False):
    import tensorflow as tf
    if cpu:
        tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(42)
    return tf

def build_model(tf):
    base = tf.keras.applications.MobileNetV3Large(
        input_shape=(224, 224, 3), include_top=False,
        weights='imagenet', include_preprocessing=True)
    base.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.4)(x)
    y = tf.keras.layers.Dense(3, activation='softmax')(x)
    model = tf.keras.Model(base.input, y)
    return base, model

def compile_stage(tf, base, model, stage):
    if stage == 'head':
        base.trainable = False
        lr = 1e-3
    elif stage == 'fine':
        base.trainable = True
        for layer in base.layers[:-60]:
            layer.trainable = False
        lr = 1e-5
    else:
        raise ValueError(stage)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss='categorical_crossentropy', metrics=['accuracy'],
                  jit_compile=False)

def training_generator(tf, rows, augment):
    import pandas as pd
    pre = tf.keras.applications.mobilenet_v3.preprocess_input
    kwargs = dict(preprocessing_function=pre)
    if augment:
        kwargs.update(rotation_range=15, width_shift_range=.1,
                      height_shift_range=.1, zoom_range=.2,
                      horizontal_flip=True, interpolation_order=1,
                      fill_mode='nearest')
    gen = tf.keras.preprocessing.image.ImageDataGenerator(**kwargs)
    frame = pd.DataFrame(rows)
    return gen.flow_from_dataframe(
        frame, x_col='crop_path', y_col='label', classes=LABELS,
        target_size=(224, 224), batch_size=32, class_mode='categorical',
        shuffle=augment, seed=42 if augment else None,
        interpolation='nearest', validate_filenames=True)
