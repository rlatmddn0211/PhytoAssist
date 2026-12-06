"""Prepare all-species raw-photo inputs for the existing paper-path audit.

No predictions are made. The completed six-species subset is unchanged.
The original full JPEG remains in its ZIP and is read without recompression.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / 'R1_Comment3_E2E_20261112'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = ROOT / 'e2e'
    out.mkdir(exist_ok=True)
    if (out / 'protocol.json').exists():
        print('E2E input protocol already frozen.')
        return
    source = ROOT / 'manifests/selected_sources.jsonl'
    groups = defaultdict(list)
    for line in source.open():
        row = json.loads(line)
        groups[row['group']].append(row)
    selected = []
    short_groups = {}
    for group, rows in sorted(groups.items()):
        dates = sorted({x['date'] for x in rows})
        if len(dates) >= 10:
            chosen = [dates[(i * (len(dates) - 1) + 4) // 9] for i in range(10)]
        else:
            chosen = dates
            short_groups[group] = len(dates)
        for day in chosen:
            for view in ['H', 'V']:
                candidates = [r for r in rows if r['date'] == day and r['view'] == view]
                if candidates:
                    selected.append(min(candidates, key=lambda r: (
                        abs(int(r['capture_time'][-4:-2])*60 + int(r['capture_time'][-2:]) - 780), r['source_id'])))
    assert len(selected) == len({r['source_id'] for r in selected})
    original = [json.loads(x) for x in (REFERENCE / 'evaluation_manifest.jsonl').open()]
    original_codes = {r['species_code'] for r in original}
    old_subset = [r for r in selected if r['species_code'] in original_codes]
    assert old_subset == original and len(old_subset) == 685
    text = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in selected)
    manifest = out / 'evaluation_manifest.jsonl'
    manifest.write_text(text)
    protocol = json.loads((REFERENCE / 'protocol.json').read_text())
    protocol.update({
        'name': 'all15_paper_reconstructed_integration_audit_input_v1',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'Inputs prepared before new nine-species inference; previous six-species outputs already known. No new inference performed.',
        'reference_protocol_sha256': sha(REFERENCE / 'protocol.json'),
        'source_pool_sha256': sha(source), 'manifest_sha256': sha(manifest),
        'n_sources': len(selected), 'n_setup_groups': len(groups),
        'by_species': dict(Counter(r['plant_name'] for r in selected)),
        'by_group': dict(Counter(r['group'] for r in selected)),
        'sample_policy': 'Same 10 evenly spaced observed dates per setup and nearest-13:00 source per available view as the six-species audit. If a setup has fewer than 10 observed dates, use all its observed dates without duplication. No filtering by model output or annotation validity.',
        'sample_scope': 'All 15 available classes. Six-species 685-photo subset is unchanged; nine sparse setups have fewer dates and only horizontal views.',
        'short_date_groups': short_groups,
        'original_six_sources_unchanged': len(old_subset),
        'raw_photo_access': 'Use image_archive/image_member from each record to obtain the original JPEG bytes; never substitute the 224px training leaf crop.',
    })
    (out / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
    shutil.copyfile(REFERENCE / 'scheduling_reference.py', out / 'scheduling_reference.py')
    print(json.dumps({k: protocol[k] for k in ['n_sources', 'n_setup_groups', 'by_species', 'original_six_sources_unchanged', 'short_date_groups']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
