"""Extract real leaf inputs and JSONs for the frozen all-species source list.

Reuse verified six-species crop bytes. Read remaining JPEG/JSON payloads from
ZIPs, apply the original crop recipe, and checkpoint every source. No training.
"""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import time
import zipfile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / 'R1_Comment1_SixClass_LOEO_20261112'
LABELS = ['normal', 'overwatered', 'underwatered']
cv2.setNumThreads(1)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def load_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def dump(path, rows):
    with path.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def process_source(row, payload, label_bytes, old_source=None, old_crops=None):
    source = dict(row)
    source['crops'] = []
    crops, errors = [], []
    metadata = json.loads(label_bytes)
    label_file = ROOT / 'source_json' / row['species_code'] / (row['source_id'] + '.json')
    label_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.write_bytes(label_bytes)
    source['local_label_path'] = str(label_file)
    source['label_sha256'] = sha(label_bytes)
    metadata_name = metadata.get('picInfo', {}).get('ImageName')
    if metadata_name and Path(metadata_name).stem != row['source_id']:
        source['metadata_image_name_warning'] = metadata_name
    dest_base = ROOT / ('data' if row['primary_cohort'] else 'extra_sparse_data') / row['species_code']
    dest_base.mkdir(parents=True, exist_ok=True)

    if old_source is not None:
        assert source['label_sha256'] == old_source['label_sha256']
        for key in ['image_sha256', 'width', 'height', 'error']:
            if key in old_source:
                source[key] = old_source[key]
        for prior in old_crops:
            destination = dest_base / (prior['crop_id'] + '.png')
            shutil.copyfile(prior['crop_path'], destination)
            assert sha(destination.read_bytes()) == prior['crop_png_sha256']
            crop = {**prior, 'crop_path': str(destination.resolve()),
                    'primary_cohort': True, 'sparse_availability_pool': False}
            crops.append(crop)
            source['crops'].append(prior['crop_id'])
        source['valid_crop_count'] = len(crops)
        assert source['valid_crop_count'] == old_source['valid_crop_count']
        source['preparation_origin'] = 'byte-verified copy of completed six-species input'
        return {'source': source, 'crops': crops, 'errors': errors}

    try:
        assert len(payload) == row['source_bytes']
        source['image_sha256'] = sha(payload)
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('image_decode_failed')
        h, w = image.shape[:2]
        source.update({'width': w, 'height': h})
        for j, annotation in enumerate(metadata.get('annotations', [])):
            try:
                polygon = annotation.get('plant_polygon', [])
                if len(polygon) < 6 or len(polygon) % 2:
                    raise ValueError('invalid_polygon_length')
                if not all(math.isfinite(float(v)) for v in polygon):
                    raise ValueError('nonfinite_polygon')
                x1, x2 = max(0, int(min(polygon[0::2]))), min(w, int(max(polygon[0::2])))
                y1, y2 = max(0, int(min(polygon[1::2]))), min(h, int(max(polygon[1::2])))
                patch = image[y1:y2, x1:x2]
                if patch.size == 0:
                    raise ValueError('empty_clipped_box')
                ok, jpg = cv2.imencode('.jpg', patch, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError('crop_jpeg_encode_failed')
                prepared = Image.open(BytesIO(jpg.tobytes())).convert('RGB').resize((224, 224), resample=Image.Resampling.NEAREST)
                crop_id = f'{row["source_id"]}_leaf{j:02d}'
                path = dest_base / (crop_id + '.png')
                prepared.save(path, format='PNG', compress_level=3)
                crops.append({**row, 'crop_id': crop_id, 'crop_path': str(path.resolve()),
                              'annotation_index': j, 'annotation_title': annotation.get('plant_polygonTitle'),
                              'box_xyxy': [x1, y1, x2, y2], 'crop_png_sha256': sha(path.read_bytes()),
                              'input_pixels_sha256': sha(np.asarray(prepared).tobytes())})
                source['crops'].append(crop_id)
            except OSError:
                raise
            except Exception as error:
                errors.append({'source_id': row['source_id'], 'annotation_index': j, 'error': repr(error)})
        if not crops:
            errors.append({'source_id': row['source_id'], 'error': 'no_valid_leaf_crop'})
    except OSError:
        raise
    except Exception as error:
        source['error'] = repr(error)
        errors.append({'source_id': row['source_id'], 'error': repr(error)})
    source['valid_crop_count'] = len(crops)
    source['preparation_origin'] = 'original JPEG decoded; original annotation crop recipe'
    return {'source': source, 'crops': crops, 'errors': errors}


def finish(records, protocol):
    sources = sorted((r['source'] for r in records), key=lambda r: r['source_id'])
    crops = sorted((c for r in records for c in r['crops']), key=lambda r: r['crop_id'])
    primary_sources = [r for r in sources if r['primary_cohort']]
    primary_crops = [r for r in crops if r['primary_cohort']]
    sparse_sources = [r for r in sources if r['sparse_availability_pool']]
    sparse_crops = [r for r in crops if r['sparse_availability_pool']]
    errors = [e for r in records for e in r['errors']]
    old_errors = json.loads((REFERENCE / 'manifests/preparation_errors.json').read_text())
    errors.extend({**e, 'origin': 'unchanged six-species preparation record'} for e in old_errors)
    dump(ROOT / 'manifests/prepared_sources.jsonl', primary_sources)
    dump(ROOT / 'manifests/crops.jsonl', primary_crops)
    dump(ROOT / 'manifests/all_prepared_sources.jsonl', sources)
    dump(ROOT / 'manifests/all_crops.jsonl', crops)
    dump(ROOT / 'manifests/sparse_prepared_sources.jsonl', sparse_sources)
    dump(ROOT / 'manifests/sparse_crops.jsonl', sparse_crops)
    save(ROOT / 'manifests/preparation_errors.json', errors)

    old_crops = {r['crop_id']: r for r in load_rows(REFERENCE / 'manifests/crops.jsonl')}
    reused = [r for r in primary_crops if r['crop_id'] in old_crops]
    assert len(reused) == len(old_crops) == 21380
    assert all(r['crop_png_sha256'] == old_crops[r['crop_id']]['crop_png_sha256'] for r in reused)
    crop_by_source = defaultdict(list)
    for crop in primary_crops:
        crop_by_source[crop['source_id']].append(crop)
    folds, per_species = [], []
    for code in protocol['cohort_species_codes']:
        species_sources = [r for r in primary_sources if r['species_code'] == code]
        extra_sources = [r for r in sources if r['species_code'] == code and not r['primary_cohort']]
        per_species.append({'code': code, 'name': species_sources[0]['plant_name'],
                            'primary_selected_sources': len(species_sources),
                            'primary_usable_sources': sum(bool(r['crops']) for r in species_sources),
                            'primary_leaf_crops': sum(r['valid_crop_count'] for r in species_sources),
                            'additional_sparse_sources_materialized': len(extra_sources),
                            'additional_sparse_leaf_crops': sum(r['valid_crop_count'] for r in extra_sources)})
        for name, place, test_place in [('L_to_B', 'L', 'B'), ('B_to_L', 'B', 'L')]:
            subsets = {
                'train': [r for r in species_sources if r['place'] == place and r['development_role'] == 'train'],
                'validation': [r for r in species_sources if r['place'] == place and r['development_role'] == 'validation'],
                'test': [r for r in species_sources if r['place'] == test_place],
                'gap': [r for r in species_sources if r['place'] == place and r['development_role'] == 'gap'],
            }
            assert not {r['group'] for r in subsets['train']} & {r['group'] for r in subsets['test']}
            assert not {r['source_id'] for r in subsets['train']} & {r['source_id'] for r in subsets['validation']}
            path = ROOT / 'folds' / (code + '_' + name)
            path.mkdir(parents=True, exist_ok=True)
            item = {'species_code': code, 'fold': name, 'subsets': {}, 'all_classes_nonempty': True}
            hashes = {}
            for subset, selected in subsets.items():
                selected_crops = [c for r in selected for c in crop_by_source[r['source_id']]]
                label_counts = Counter(c['label'] for c in selected_crops)
                item['subsets'][subset] = {'selected_sources': len(selected),
                                          'usable_sources': sum(bool(r['crops']) for r in selected),
                                          'leaf_crops': len(selected_crops),
                                          'label_source_counts': dict(Counter(r['label'] for r in selected if r['crops'])),
                                          'label_crop_counts': dict(label_counts),
                                          'groups': sorted({r['group'] for r in selected})}
                if subset != 'gap' and set(label_counts) != set(LABELS):
                    item['all_classes_nonempty'] = False
                dump(path / (subset + '.jsonl'), [
                    {k: c[k] for k in ['crop_id', 'crop_path', 'source_id', 'label', 'label_index', 'group']}
                    for c in selected_crops])
                (path / (subset + '_sources.txt')).write_text(''.join(r['source_id'] + '\n' for r in selected))
                hashes[subset] = {r['image_sha256'] for r in selected if r.get('image_sha256')}
            item['source_hash_overlap_train_validation'] = len(hashes['train'] & hashes['validation'])
            item['source_hash_overlap_development_test'] = len((hashes['train'] | hashes['validation'] | hashes['gap']) & hashes['test'])
            assert item['source_hash_overlap_development_test'] == 0
            assert item['source_hash_overlap_train_validation'] == 0
            save(path / 'summary.json', item)
            folds.append(item)
    assert len(folds) == 30
    summary = {'completed_at_utc': stamp(), 'primary_selected_sources': len(primary_sources),
               'primary_usable_sources': sum(bool(r['crops']) for r in primary_sources),
               'primary_leaf_crops': len(primary_crops), 'all_materialized_sources': len(sources),
               'all_materialized_leaf_crops': len(crops), 'sparse_pool_sources': len(sparse_sources),
               'sparse_pool_leaf_crops': len(sparse_crops), 'original_six_leaf_crops_identical': len(reused),
               'folds': folds, 'per_species': per_species, 'errors': len(errors),
               'all_30_folds_have_three_nonempty_classes': all(x['all_classes_nonempty'] for x in folds),
               'new_models_trained': 0, 'test_metrics_computed': False,
               'crop_manifest_sha256': sha((ROOT / 'manifests/crops.jsonl').read_bytes()),
               'source_manifest_sha256': sha((ROOT / 'manifests/prepared_sources.jsonl').read_bytes()),
               'scope': 'Real input extraction and partition preparation; sparse duration and pot-replication limits remain.'}
    save(ROOT / 'manifests/preparation_summary.json', summary)
    print('PREPARATION_COMPLETE', json.dumps({k: v for k,v in summary.items() if k not in ['folds', 'per_species']}, ensure_ascii=False), flush=True)


def main():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    manifest = ROOT / 'manifests/materialization_sources.jsonl'
    assert sha(manifest.read_bytes()) == protocol['materialization_manifest_sha256']
    rows = load_rows(manifest)
    journal = ROOT / 'manifests/materialization_journal.jsonl'
    records = load_rows(journal) if journal.exists() else []
    completed = {r['source']['source_id'] for r in records}
    assert len(completed) == len(records)
    old_sources = {r['source_id']: r for r in load_rows(REFERENCE / 'manifests/prepared_sources.jsonl')}
    old_crops = defaultdict(list)
    for r in load_rows(REFERENCE / 'manifests/crops.jsonl'):
        old_crops[r['source_id']].append(r)
    zips = {}
    def archive(path):
        if path not in zips:
            zips[path] = zipfile.ZipFile(path)
        return zips[path]
    todo = [r for r in rows if r['source_id'] not in completed]
    reuse = [r for r in todo if r['source_id'] in old_sources]
    fresh = [r for r in todo if r['source_id'] not in old_sources]
    fresh.sort(key=lambda r: (r['image_archive'], archive(r['image_archive']).getinfo(r['image_member']).header_offset))
    ordered = reuse + fresh
    start = time.monotonic()
    initial_count = len(records)
    total_crops = sum(len(r['crops']) for r in records)
    print(json.dumps({'total_sources': len(rows), 'already_done': initial_count,
                      'six_species_sources_to_reuse': len(reuse), 'new_sources_to_decode': len(fresh),
                      'workers': 4}, ensure_ascii=False), flush=True)
    with journal.open('a') as log, ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()
        def collect():
            nonlocal total_crops
            result = pending.popleft().result()
            log.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
            records.append(result)
            total_crops += len(result['crops'])
            if len(records) % 100 == 0 or len(records) == len(rows):
                log.flush()
                elapsed = time.monotonic() - start
                progress = {'updated_at_utc': stamp(), 'sources_done': len(records), 'sources_total': len(rows),
                            'leaf_crops': total_crops, 'elapsed_seconds_this_run': elapsed,
                            'sources_per_second_this_run': (len(records) - initial_count) / max(elapsed, .001),
                            'current_species': result['source']['plant_name'],
                            'disk_free_bytes': shutil.disk_usage(ROOT).free}
                save(ROOT / 'logs/preparation_progress.json', progress)
                if len(records) % 500 == 0 or len(records) == len(rows):
                    print(json.dumps(progress, ensure_ascii=False), flush=True)
                if progress['disk_free_bytes'] < 2_000_000_000:
                    raise RuntimeError('Paused before disk exhaustion: below 2 GB free.')
        for row in ordered:
            label_bytes = archive(row['label_archive']).read(row['label_member'])
            if row['source_id'] in old_sources:
                future = pool.submit(process_source, row, None, label_bytes,
                                     old_sources[row['source_id']], old_crops[row['source_id']])
            else:
                payload = archive(row['image_archive']).read(row['image_member'])
                future = pool.submit(process_source, row, payload, label_bytes)
            pending.append(future)
            if len(pending) >= 12:
                collect()
        while pending:
            collect()
    for z in zips.values():
        z.close()
    assert len(records) == len(rows)
    finish(records, protocol)


if __name__ == '__main__':
    main()
