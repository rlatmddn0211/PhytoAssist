"""Build a usable 15-species dataset index over the original ZIP archives.

All available paired source images are indexed. No subsampling, model fitting,
image modification, or original-archive modification occurs. This does not
recover unpublished observations or the historical detector train/test split.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'dataset'
OLD = ROOT.parent / 'Reviewer1_Comments1_3_DataAudit_20261112'
STATE = {'건조': 'underwatered', '일반': 'normal', '과습': 'overwatered'}
EXPECTED_STATE = {'1': '건조', '2': '일반', '3': '과습'}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    DEST.mkdir(exist_ok=True)
    if (DEST / 'dataset_summary.json').exists():
        print('Dataset already built:', DEST)
        return
    assert shutil.disk_usage(ROOT).free > 3_000_000_000
    mapping = json.loads((ROOT / 'archive_mapping.json').read_text())
    archive_ids = [a['local_archive_id'] for a in mapping]
    archives = {str(a['local_archive_id']): {
        'path': a['local_path'], 'relative_to_volume': a['local_relative_to_volume'],
        'official_file_id': a['official_file_id'], 'bytes': a['official_bytes']}
        for a in mapping}
    for a in archives.values():
        assert Path(a['path']).stat().st_size == a['bytes']
    save(DEST / 'archives.json', archives)
    species = json.loads((ROOT / 'species_coverage.json').read_text())
    files, paths, digesters = {}, {}, {}
    for s in species:
        folder = DEST / f"{s['code']}_{s['name']}"
        folder.mkdir(exist_ok=True)
        path = folder / 'sources.jsonl.partial'
        paths[s['code']] = path
        files[s['code']] = path.open('w')
        digesters[s['code']] = hashlib.sha256()
    db = sqlite3.connect(f'file:{(OLD / "dataset_inventory.sqlite").resolve()}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    marks = ','.join('?' for _ in archive_ids)
    query = f'''WITH images AS (
        SELECT m.stem,m.archive_id,m.member,m.bytes,m.crc,
               ROW_NUMBER() OVER(PARTITION BY m.stem ORDER BY
                 CASE a.kind WHEN 'TS' THEN 0 WHEN 'VS' THEN 1 ELSE 2 END,
                 m.archive_id,m.member) priority
        FROM members m JOIN archives a USING(archive_id)
        WHERE m.extension='.jpg' AND m.archive_id IN ({marks})
    ) SELECT l.stem,l.species,l.plant_name,l.pot_group,l.class_id,l.day,l.capture_time,
             l.environment,l.soil_state,l.treatment,l.view,l.annotation_count,
             l.archive_id label_archive_id,l.member label_member,l.kind label_source,
             i.archive_id image_archive_id,i.member image_member,i.bytes image_bytes,i.crc
      FROM canonical_labels l LEFT JOIN images i ON l.stem=i.stem AND i.priority=1
      ORDER BY l.species,l.stem'''
    counts = Counter()
    groups = defaultdict(Counter)
    flags = []
    seen = set()
    for r in db.execute(query, archive_ids):
        assert r['image_archive_id'] is not None, f"No image in official archives: {r['stem']}"
        assert str(r['label_archive_id']) in archives
        assert r['stem'] not in seen
        seen.add(r['stem'])
        quality = []
        if r['class_id'] != r['pot_group']:
            quality.append('class_id_conflicts_with_filename')
        if r['capture_time'][2:8] != r['day']:
            quality.append('capture_date_conflicts_with_filename')
        if EXPECTED_STATE[r['treatment']] != r['environment']:
            quality.append('environment_conflicts_with_filename')
        record = {
            'source_id': r['stem'], 'species_code': r['species'], 'plant_name': r['plant_name'],
            'setup_group': r['pot_group'], 'place': r['pot_group'].split('-')[-2],
            'environment': r['environment'], 'label': STATE[r['environment']],
            'view': r['view'], 'capture_time': r['capture_time'],
            'image_archive_id': r['image_archive_id'], 'image_member': r['image_member'],
            'image_bytes': r['image_bytes'], 'image_zip_crc': r['crc'],
            'label_archive_id': r['label_archive_id'], 'label_member': r['label_member'],
            'label_source': r['label_source'], 'annotation_count': r['annotation_count'],
            'quality_flags': quality,
        }
        line = json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n'
        files[r['species']].write(line)
        digesters[r['species']].update(line.encode())
        counts[r['species']] += 1
        groups[r['species']][r['pot_group']] += 1
        if quality:
            flags.append({'source_id': r['stem'], 'flags': quality})
        if len(seen) % 50000 == 0:
            print('INDEXED', len(seen), flush=True)
    assert len(seen) == 446206
    for s in species:
        code = s['code']
        assert counts[code] == s['public_paired_source_ids']
        assert len(groups[code]) == 6
        files[code].close()
        final = paths[code].with_name('sources.jsonl')
        paths[code].replace(final)
        save(final.parent / 'summary.json', {
            **s, 'manifest_sha256': digesters[code].hexdigest(),
            'manifest': 'sources.jsonl', 'group_counts': dict(groups[code]),
            'input_unit': 'original photograph paired with one canonical JSON record',
            'sampling': 'All available paired source IDs; no selection by image appearance or model result.',
        })
    db.close()
    shutil.copyfile(ROOT / 'archive_dataset.py', DEST / 'archive_dataset.py')
    shutil.copyfile(ROOT / 'group_coverage.json', DEST / 'group_coverage.json')
    save(DEST / 'quality_flags.json', flags)
    readme = '''PhytoAssist 15종 ZIP 기반 데이터셋

현재 공개된 원본 ZIP을 그대로 읽는 구성입니다. 원본 사진을 중복 추출하지 않았습니다.
15종의 sources.jsonl에는 총 446,206개 고유 사진과 대응 JSON 위치가 포함되어 있습니다.
archives.json은 각 archive_id를 실제 외장하드의 ZIP 경로에 연결합니다.
archive_dataset.py의 iter_species()/read_sample()로 사진과 JSON을 불러올 수 있습니다.

이 목록에는 현재 보유 자료가 모두 포함되지만, 9개 조합은 보조자료에만 소량 있습니다.
group_coverage.json과 종별 summary.json에서 자료량 차이를 확인할 수 있습니다.
quality_flags.json의 메타데이터 충돌 1건은 평가 표본에서 격리해야 합니다.
Environment는 관수처리 범주이며, 직접 측정한 잎 수분 상태 정답을 의미하지 않습니다.

학습/검증/test 분할은 아직 이 전체 목록에 배정하지 않았습니다.
기존 탐지 모델의 과거 test 목록을 복구한 결과도 아닙니다.
분할 후 사용할 사진만 필요할 때 ZIP에서 읽으면 되므로 전체 1.3TB 압축 해제가 필수는 아닙니다.
외장하드는 현재 NTFS 읽기 전용이라 이 구성 파일을 로컬 작업 폴더에 저장했습니다.
'''
    (DEST / 'README.txt').write_text(readme)
    result = {
        'built_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'All available 15-species paired-source records indexed; no new training or inference.',
        'data_access': 'Archive-backed; files read on demand from the original external ZIPs.',
        'source_image_json_pairs': len(seen), 'species': len(species),
        'setup_groups': sum(len(g) for g in groups.values()), 'metadata_conflict_sources': len(flags),
        'sparse_groups': 9, 'new_observations_acquired': 0,
        'species_counts': dict(counts), 'manifest_hashes': {c: h.hexdigest() for c,h in digesters.items()},
        'original_archives_modified': False, 'historical_test_split_recovered': False,
    }
    save(DEST / 'dataset_summary.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
