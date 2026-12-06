"""Publish the verified catalogue to one new directory on the external drive.

Original archives, previous experiment data and model checkpoints are never changed.
This is a catalogue of available data, not a claim of complete experimental coverage.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'Reviewer1_Comments1_3_DataAudit_20261112'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=Path, required=True,
                        help='Output directory for the verified catalogue.')
    destination = parser.parse_args().destination.expanduser()
    summary = json.loads((ROOT / 'coverage_summary.json').read_text())
    assert summary['matched_local_files'] == summary['official_files'] == 52
    assert shutil.disk_usage(destination.parent).free > 2_000_000_000
    destination.mkdir(exist_ok=True)
    if (destination / 'catalogue_complete.json').exists():
        print('Verified catalogue already published:', destination)
        return
    evidence = destination / 'evidence'
    evidence.mkdir(exist_ok=True)
    outputs = {}
    for filename in ['archive_mapping.json', 'group_coverage.json', 'species_coverage.json',
                     'missing_main_series.json', 'coverage_summary.json',
                     'provider_inquiry_draft.txt', 'data_coverage_report.txt',
                     'audit_public_coverage.py', 'publish_catalog.py']:
        source, target = ROOT / filename, destination / filename
        shutil.copyfile(source, target)
        outputs[filename] = sha(target)
        assert outputs[filename] == sha(source)
    src = ROOT / 'evidence/official_filelist_20261115.json'
    shutil.copyfile(src, evidence / src.name)
    outputs['evidence/' + src.name] = sha(evidence / src.name)

    temporary_db = destination / 'source_inventory.partial.sqlite'
    source_db = sqlite3.connect(f'file:{(PREVIOUS / "dataset_inventory.sqlite").resolve()}?mode=ro', uri=True)
    target_db = sqlite3.connect(temporary_db)
    source_db.backup(target_db, pages=1024)
    assert target_db.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
    assert target_db.execute('SELECT count(*) FROM canonical_labels').fetchone()[0] == summary['paired_unique_sources']
    target_db.close()
    source_db.close()
    temporary_db.replace(destination / 'source_inventory.sqlite')
    outputs['source_inventory.sqlite'] = sha(destination / 'source_inventory.sqlite')

    species = json.loads((ROOT / 'species_coverage.json').read_text())
    groups = json.loads((ROOT / 'group_coverage.json').read_text())
    archives = json.loads((ROOT / 'archive_mapping.json').read_text())
    for s in species:
        folder = destination / 'species' / f"{s['code']}_{s['name']}"
        folder.mkdir(parents=True, exist_ok=True)
        subset = [a for a in archives if f"_{s['code']}." in a['official_path'] or a['official_path'].endswith('/SbL.zip')]
        item = {**s, 'groups': [g for g in groups if g['species'] == s['code']],
                'raw_archives': subset, 'dataset_sqlite': '../../source_inventory.sqlite',
                'source_access': 'Original archives remain at the paths in raw_archives; no large duplicate extraction was performed.',
                'coverage_status': 'main_series_in_all_six_groups' if s['main_series_groups'] == 6 else 'additional_main_series_needed'}
        (folder / 'index.json').write_text(json.dumps(item, ensure_ascii=False, indent=2) + '\n')
    result = {
        'published_at_utc': datetime.now(timezone.utc).isoformat(), 'directory': str(destination),
        'status': 'Available public-data catalogue complete; full 15-species longitudinal coverage is NOT complete.',
        'species_index_folders': len(species), 'source_image_json_pairs': summary['paired_unique_sources'],
        'copied_file_sha256': outputs, 'source_archives_modified': False,
        'new_model_training_or_inference': False,
    }
    (destination / 'catalogue_complete.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    (ROOT / 'external_catalogue_record.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'copied_file_sha256'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
