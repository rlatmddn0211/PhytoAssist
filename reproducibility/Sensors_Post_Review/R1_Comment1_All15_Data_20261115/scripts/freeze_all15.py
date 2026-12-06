"""Extend the frozen six-species source selection to all 15 available species.

Uses the same selection code and chronology. In addition, retain every source
in the nine sparse groups as a separate materialized availability pool. Those
extra frames are not quietly added to the matched-protocol experiment.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POST = ROOT.parent
REFERENCE = POST / 'R1_Comment1_SixClass_LOEO_20261112'
CATALOG = POST / 'All15_Data_Preparation_20261115'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    for folder in ['manifests', 'evidence', 'data', 'logs', 'source_json', 'folds', 'e2e']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    if (ROOT / 'manifests/materialization_sources.jsonl').exists():
        print('Source manifests already frozen; not resampling.')
        return
    source_script = REFERENCE / 'scripts/prepare_data.py'
    spec = importlib.util.spec_from_file_location('previous_prepare', source_script)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.ROOT = ROOT
    legacy.CODES = [f'{i:02d}' for i in range(1, 16)]
    legacy.AUDIT = POST / 'Reviewer1_Comments1_3_DataAudit_20261112'
    selected = legacy.freeze()
    reference = [json.loads(x) for x in (REFERENCE / 'manifests/selected_sources.jsonl').open()]
    old_codes = {x['species_code'] for x in reference}
    current_six = [x for x in selected if x['species_code'] in old_codes]
    assert current_six == reference, 'Original six-species source selection changed'
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    protocol.update({
        'status': 'Source selection frozen before new nine-species preparation, training and inference; prior six-species results already known.',
        'reference_root': str(REFERENCE), 'reference_protocol_sha256': sha(REFERENCE / 'protocol.json'),
        'reference_selection_script_sha256': sha(source_script),
        'extension_script_sha256': sha(__file__),
        'original_six_source_rows_identical': True,
        'scope': 'Fifteen-species extension using the same source sampling, preprocessing and environment-held-out folds; nine sparse setups retained and reported explicitly.',
        'run_order': 'Data preparation only. Thirty environment-held-out fold manifests; no new models fitted.',
        'reference_label': 'Environment irrigation-treatment category, not measured VWC or direct leaf-state ground truth.',
        'sparse_pool_policy': 'Materialize every available source in the nine sparse setups separately; do not count added frames as independent pots/dates and do not add them silently to the same-protocol cohort.',
    })
    sparse = json.loads((CATALOG / 'missing_main_series.json').read_text())
    sparse_groups = {x['pot_group'] for x in sparse}
    archives = json.loads((CATALOG / 'dataset/archives.json').read_text())
    primary_by_id = {x['source_id']: x for x in selected}
    supplemental = []
    for path in sorted((CATALOG / 'dataset').glob('*/sources.jsonl')):
        for line in path.open():
            r = json.loads(line)
            if r['setup_group'] not in sparse_groups or r['quality_flags']:
                continue
            if r['source_id'] in primary_by_id:
                supplemental.append(dict(primary_by_id[r['source_id']]))
                continue
            group = r['setup_group']
            date = datetime.strptime(r['capture_time'][:8], '%Y%m%d').date().isoformat()
            cut = protocol['group_date_cutoffs'][group]
            role = 'validation' if date >= cut['validation_start'] else ('train' if date < cut['training_dates_before'] else 'gap')
            minute = int(r['capture_time'][-4:-2]) * 60 + int(r['capture_time'][-2:])
            bin_id = next((i for i, (lo, hi, _) in enumerate(legacy.BINS) if lo <= minute < hi), None)
            supplemental.append({
                'source_id': r['source_id'], 'species_code': r['species_code'], 'plant_name': r['plant_name'],
                'group': group, 'place': r['place'], 'treatment_code': group.split('-')[-1],
                'label': r['label'], 'label_index': legacy.LABELS.index(r['label']),
                'view': r['view'], 'date': date, 'capture_time': r['capture_time'], 'time_bin': bin_id,
                'image_archive': archives[str(r['image_archive_id'])]['path'], 'image_member': r['image_member'],
                'source_bytes': r['image_bytes'], 'source_zip_crc': r['image_zip_crc'],
                'label_archive': archives[str(r['label_archive_id'])]['path'], 'label_member': r['label_member'],
                'label_source': r['label_source'], 'development_role': role,
            })
    supplemental.sort(key=lambda r: r['source_id'])
    assert len(supplemental) == sum(x['images'] for x in sparse)
    merged = {x['source_id']: {**x, 'primary_cohort': True, 'sparse_availability_pool': x['group'] in sparse_groups}
              for x in selected}
    for row in supplemental:
        merged.setdefault(row['source_id'], {**row, 'primary_cohort': False, 'sparse_availability_pool': True})
    materialization = [merged[key] for key in sorted(merged)]
    legacy.write_jsonl(ROOT / 'manifests/sparse_available_sources.jsonl', supplemental)
    legacy.write_jsonl(ROOT / 'manifests/materialization_sources.jsonl', materialization)
    protocol['sparse_group_source_counts'] = {x['pot_group']: x['images'] for x in sparse}
    protocol['sparse_availability_sources'] = len(supplemental)
    protocol['materialization_sources'] = len(materialization)
    protocol['materialization_manifest_sha256'] = sha(ROOT / 'manifests/materialization_sources.jsonl')
    save(ROOT / 'protocol.json', protocol)
    save(ROOT / 'evidence/frozen_source_counts.json', {
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'primary_sources': len(selected), 'primary_by_species': dict(Counter(r['plant_name'] for r in selected)),
        'original_six_sources_reused': len(reference),
        'all_sparse_sources_retained': len(supplemental),
        'unique_sources_to_materialize': len(materialization),
        'materialization_by_species': dict(Counter(r['plant_name'] for r in materialization)),
        'models_trained': 0,
    })
    print(json.dumps(json.loads((ROOT / 'evidence/frozen_source_counts.json').read_text()), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
