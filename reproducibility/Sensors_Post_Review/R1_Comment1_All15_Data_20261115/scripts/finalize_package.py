"""Package prepared inputs, preserving the primary six-species protocol.

Run only after materialize_all15.py finishes. The optional full-sparse variant
uses all already-frozen available photos from sparse setups, with exactly the
same group boundary and date cutoffs; it never manufactures additional dates.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['normal', 'overwatered', 'underwatered']


def read(path):
    return [json.loads(line) for line in path.open()]


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def dump(path, rows):
    with path.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def main():
    summary = json.loads((ROOT / 'manifests/preparation_summary.json').read_text())
    assert summary['all_materialized_sources'] == 27235
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    sources = read(ROOT / 'manifests/all_prepared_sources.jsonl')
    crops = read(ROOT / 'manifests/all_crops.jsonl')
    by_source = defaultdict(list)
    for row in crops:
        by_source[row['source_id']].append(row)
    variant_folds = []
    for code in protocol['cohort_species_codes']:
        local = [r for r in sources if r['species_code'] == code]
        for name, place, held_out in [('L_to_B', 'L', 'B'), ('B_to_L', 'B', 'L')]:
            parts = {
                'train': [r for r in local if r['place'] == place and r['development_role'] == 'train'],
                'validation': [r for r in local if r['place'] == place and r['development_role'] == 'validation'],
                'test': [r for r in local if r['place'] == held_out],
                'gap': [r for r in local if r['place'] == place and r['development_role'] == 'gap'],
            }
            path = ROOT / 'folds_all_available_sparse' / (code + '_' + name)
            path.mkdir(parents=True, exist_ok=True)
            result = {'species_code': code, 'fold': name, 'subsets': {}}
            for part, items in parts.items():
                leaf_rows = [c for r in items for c in by_source[r['source_id']]]
                dump(path / (part + '.jsonl'), [
                    {k: c[k] for k in ['crop_id', 'crop_path', 'source_id', 'label', 'label_index', 'group']}
                    for c in leaf_rows])
                (path / (part + '_sources.txt')).write_text(''.join(r['source_id'] + '\n' for r in items))
                result['subsets'][part] = {
                    'selected_sources': len(items), 'usable_sources': sum(bool(r['crops']) for r in items),
                    'leaf_crops': len(leaf_rows),
                    'label_source_counts': dict(Counter(r['label'] for r in items if r['crops'])),
                    'label_crop_counts': dict(Counter(c['label'] for c in leaf_rows)),
                    'groups': sorted({r['group'] for r in items}),
                }
            result['all_classes_nonempty'] = all(
                set(result['subsets'][part]['label_crop_counts']) == set(LABELS)
                for part in ['train', 'validation', 'test'])
            hashes = {part: {r['image_sha256'] for r in items if r.get('image_sha256')}
                      for part, items in parts.items()}
            result['source_hash_overlap_train_validation'] = len(hashes['train'] & hashes['validation'])
            result['source_hash_overlap_development_test'] = len(
                (hashes['train'] | hashes['validation'] | hashes['gap']) & hashes['test'])
            assert result['source_hash_overlap_train_validation'] == 0
            assert result['source_hash_overlap_development_test'] == 0
            assert result['all_classes_nonempty'], (code, name)
            save(path / 'summary.json', result)
            variant_folds.append(result)
    save(ROOT / 'manifests/all_available_sparse_fold_summary.json', variant_folds)
    variant_protocol = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'Optional input variant, prepared before any new model fit or inference.',
        'primary_protocol': 'protocol.json',
        'source_manifest': 'manifests/all_prepared_sources.jsonl',
        'crop_manifest': 'manifests/all_crops.jsonl',
        'source_manifest_sha256': hashlib.sha256((ROOT / 'manifests/all_prepared_sources.jsonl').read_bytes()).hexdigest(),
        'selection': 'Primary temporally sampled sources plus every remaining available source in the nine sparse setups. The union was frozen in materialization_sources.jsonl before extraction.',
        'splitting': 'Identical setup groups and original group_date_cutoffs; no extra observations assigned across an existing boundary.',
        'additional_sources': summary['all_materialized_sources'] - summary['primary_selected_sources'],
        'same_six_species': True,
        'replication': 'More repeated photographs, not more plants or dates. Imbalance and limited date coverage remain.',
        'folds': len(variant_folds), 'training_performed': False,
    }
    save(ROOT / 'protocol_all_available_sparse.json', variant_protocol)

    group_rows = []
    for group in sorted({r['group'] for r in sources}):
        rows = [r for r in sources if r['group'] == group]
        main_rows = [r for r in rows if r['primary_cohort']]
        group_rows.append({
            'group': group, 'species_code': rows[0]['species_code'], 'plant_name': rows[0]['plant_name'],
            'place': rows[0]['place'], 'treatment_label': rows[0]['label'],
            'primary_selected_sources': len(main_rows),
            'primary_usable_sources': sum(bool(r['crops']) for r in main_rows),
            'primary_leaf_crops': sum(r['valid_crop_count'] for r in main_rows),
            'all_materialized_sources': len(rows),
            'all_materialized_leaf_crops': sum(r['valid_crop_count'] for r in rows),
            'observed_dates': len({r['date'] for r in rows}),
            'first_date': min(r['date'] for r in rows), 'last_date': max(r['date'] for r in rows),
            'primary_role_source_counts': dict(Counter(r['development_role'] for r in main_rows)),
            'all_role_source_counts': dict(Counter(r['development_role'] for r in rows)),
            'sparse_availability_pool': rows[0]['sparse_availability_pool'],
        })
    save(ROOT / 'manifests/group_counts.json', group_rows)
    e2e = json.loads((ROOT / 'e2e/protocol.json').read_text())
    lines = [
        'PhytoAssist 15종 실제 입력 데이터 구축 결과',
        '완료 시각(UTC): ' + summary['completed_at_utc'],
        '',
        f"기존 6종과 같은 표본 추출 기준: {summary['primary_selected_sources']:,}장 선택, {summary['primary_usable_sources']:,}장에 유효한 잎 이미지 존재, 잎 이미지 {summary['primary_leaf_crops']:,}개.",
        f"부족 조합의 가용 사진을 모두 포함한 전체 추출: 원본 대응 JSON {summary['all_materialized_sources']:,}개, 잎 이미지 {summary['all_materialized_leaf_crops']:,}개.",
        f"기존 6종 잎 이미지 {summary['original_six_leaf_crops_identical']:,}개는 이전 파일과 SHA-256이 동일함.",
        '재다운로드 및 모델 학습/추론은 수행하지 않음. 원본 ZIP 및 기존 실험 결과는 변경하지 않음.',
        '',
        '실제 파일 위치',
        '  data/01 ... data/15: 기존 기준으로 추출한 224×224 RGB 잎 이미지 PNG.',
        '  extra_sparse_data/: 부족 조합에서 추가 추출한 잎 이미지 PNG.',
        '  source_json/: 선택한 모든 원본 사진에 대응하는 JSON 원본 바이트.',
        '  manifests/prepared_sources.jsonl, crops.jsonl: 기존 기준의 사진·잎 이미지 목록.',
        '  manifests/all_prepared_sources.jsonl, all_crops.jsonl: 추가 표본을 포함한 전체 목록.',
        '  folds/: 15종 × 2방향 = 30개 거실/베란다 분리. 각 폴더의 train/validation/test/gap.jsonl에 실제 입력 파일 경로.',
        '  folds_all_available_sparse/: 부족 조합의 가용 사진 전체를 포함한 별도 30개 분할. 기존 6종은 동일.',
        '  manifests/group_counts.json: 90개 환경·처리 조합의 사진 수, 잎 수, 촬영 날짜 수.',
        '  evidence/package_verification.json: 생성 파일 및 분할의 최종 검증 결과.',
        f"  e2e/evaluation_manifest.jsonl: 원본 사진 {e2e['n_sources']:,}장의 전체 파이프라인 입력 목록(15종, 90개 조합).",
        '',
        '원본 JPEG 접근',
        '  JPEG 전체는 외장하드 ZIP에 보존되어 있으며 각 행의 image_archive/image_member로 읽는다.',
        '  scripts/load_inputs.py의 original_jpeg()로 원본 바이트를 읽을 수 있다.',
        '  전체 파이프라인에는 이 JPEG를 사용해야 한다. 학습용 224px 잎 이미지를 원본 사진으로 대신 사용하지 않는다.',
        '  외장하드는 NTFS 읽기 전용이라 생성물은 이 로컬 폴더에 저장했다.',
        '',
        '표본 및 분할 기준',
        '  각 조합·날짜·촬영 방향(H/V)에서 09:00/13:00/17:00에 가까운 사진을 최대 한 장씩 선택.',
        '  학습 쪽 장소에서 마지막 20% 촬영 날짜를 검증으로 분리하고, 직전 2일은 학습에서 제외.',
        '  반대 장소의 조합 전체를 시험으로 유지한다. 같은 사진의 잎들은 항상 같은 분할에 속한다.',
        '  두 방향을 각각 별도로 학습·평가해야 한다. 서로 다른 방향의 모델이나 시험 자료를 섞지 않는다.',
        '  관수처리 Environment가 분류 라벨이다. VWC 임계값이나 잎별 생리적 정답으로 해석하지 않는다.',
        '',
        '종별 실제 추출량',
    ]
    for row in summary['per_species']:
        lines.append(f"  {row['code']} {row['name']}: 기본 선택 {row['primary_selected_sources']:,}장 / 유효 {row['primary_usable_sources']:,}장 / 잎 {row['primary_leaf_crops']:,}개; 추가 사진 {row['additional_sparse_sources_materialized']:,}장 / 추가 잎 {row['additional_sparse_leaf_crops']:,}개.")
    lines += ['', '촬영된 날짜 수가 적은 조합 (2~7개의 관측 날짜를 뜻하며 연속 촬영 기간 2~7일이라는 뜻은 아님)']
    for row in group_rows:
        if row['sparse_availability_pool']:
            lines.append(f"  {row['group']} {row['plant_name']}: {row['observed_dates']}개 촬영 날짜, 기본 {row['primary_selected_sources']}장, 가용 전체 {row['all_materialized_sources']}장.")
    lines += [
        '',
        '해석 범위',
        '  새 모델을 해당 외부 분할로 재학습해야 장소·조합 분리 평가가 된다. 기존 최종 모델에 적용하는 것만으로 독립 시험이 되지 않는다.',
        '  원래 배포 모델의 학습 사진 목록은 복원되지 않았으므로 E2E 목록은 통합 경로 점검용이며 독립 화분 일반화 검증이 아니다.',
        '  이 입력 구축만으로 기존 탐지기 Table 5가 독립 test 성능이었다는 사실이 입증되지는 않는다.',
        '  희소 조합의 날짜·표본 불균형과 물리적 개체 반복 수 제한을 평가 보고서에 함께 밝혀야 한다.',
    ]
    (ROOT / 'README_데이터구축결과.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'packaged': True, 'primary_folds': 30, 'all_available_sparse_folds': 30,
                      'e2e_sources': e2e['n_sources'], 'groups': len(group_rows)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
