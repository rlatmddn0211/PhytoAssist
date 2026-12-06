"""Create the final consolidated report only after all result checks pass."""
from shared import *
from classification_inputs import STAGES

def percent(value):return f'{100*value:.2f}%'

def main():
    loaded={}
    for stage,sub in [('01_e2e',''),('02_environment_holdout','results'),('03_image_random_control','results'),('04_leaf_detector_test','')]:
        directory=ROOT/stage/sub;v=json.loads((directory/'verification.json').read_text())
        assert v.get('passed',v.get('status')=='passed')
        assert v['summary_sha256']==sha(directory/'summary.json')
        loaded[stage]=json.loads((directory/'summary.json').read_text())
    e=loaded['01_e2e'];h=loaded['02_environment_holdout'];r=loaded['03_image_random_control'];d=loaded['04_leaf_detector_test']
    comp=json.loads((ROOT/'03_image_random_control/results/comparison.json').read_text())
    lines=['PhytoAssist 15종 추가 실험 결과',f'집계 시각(UTC): {stamp()}','',
        '1. End-to-end 통합 평가',
        f"입력 {e['n_inputs']:,}장. 종+관수처리 범주 동시 일치율(실패 포함): {percent(e['metrics']['joint_species_state_agreement_all_inputs']['value'])}",
        f"상태 출력 비율: {percent(e['metrics']['final_state_output_coverage']['value'])}; 상태 출력이 있는 사진에서 종+범주 동시 일치율: {percent(e['metrics']['joint_species_state_agreement_conditional_on_output']['value'])}",
        f"전체 입력 종 top-1 정확도: {percent(e['metrics']['species_top1_accuracy_all_inputs']['value'])}",
        f"관수 날짜 규칙 일치율: {percent(e['metrics']['exact_date_agreement']['value'])} (토양 재배 14종, 이미지마다 3개의 가상 달력 조건)",
        '관수처리 Environment 라벨 및 논문에서 재구현한 규칙과의 일치도이다. 실제 관수 필요성/최적 날짜/생육 개선을 검증한 것이 아니다.',
        '기존 모델의 원래 학습 사진과의 중복은 확인되지 않았으므로 이 수치를 독립 화분 일반화로 해석하지 않는다.','',
        '2. 화분·환경 분리 평가 / 3. 동일 표본 수 이미지 랜덤 대조',
        f"각 실험: 선택 원본 {h['selected_sources']:,}장; 평가 가능한 원본 {h['scored_sources']:,}장; 잎 crop {h['leaf_crops']:,}개.",
        '종별 두 방향(거실→베란다, 베란다→거실), 총 30개 모델/설계. 기존 6종의 모델 12개를 유지하고 나머지 9종 모델 18개를 각 설계에서 추가 학습했다.',
        f"화분·환경 분리 원본 사진 정확도: {percent(h['source']['accuracy'])}; macro-F1: {h['source']['macro_f1']:.4f}",
        f"이미지 랜덤 분리 원본 사진 정확도: {percent(r['source']['accuracy'])}; macro-F1: {r['source']['macro_f1']:.4f}",
        f"랜덤−화분·환경 분리 정확도 차이: {100*comp['random_minus_holdout']['accuracy']:.2f} percentage points",
        '전체 사진이 아니라 동일한 선택 표본과 학습량을 맞춘 재학습 비교다. 화분, 환경, 개발 자료의 시간 구조가 함께 달라지므로 성능 차이를 특정 원인 하나로 단정하지 않는다.',
        '라벨은 관수처리 범주이며 직접 측정한 잎 수분 상태 정답이 아니다. 촬영 날짜가 적은 일부 그룹의 한계가 유지된다.','',
        '식물 | 분리 정확도 | 분리 macro-F1 | 랜덤 정확도 | 랜덤 macro-F1']
    for hs in h['species']:
        rs=next(x for x in r['species'] if x['species_code']==hs['species_code'])
        lines.append(f"{hs['plant_name']} | {percent(hs['source']['accuracy'])} | {hs['source']['macro_f1']:.4f} | {percent(rs['source']['accuracy'])} | {rs['source']['macro_f1']:.4f}")
    lines+=['','4. 잎 검출기 평가','식물 | 평가 사진 수 | mAP@0.5 | mAP@0.5:0.95 | 독립성']
    for code,ds in d['per_species'].items():
        m=ds['metrics'];ap=m['AP_confidence_floor_0_001'];ind='TS 밖 별도 자료' if ds['independence']=='outside_entire_TS_source_pool' else '당시 분할 목록 미확보: 독립성 미확인'
        lines.append(f"{ds['plant_name']} | {m['images_with_usable_ground_truth']} | {ap['metrics/mAP50(B)']:.4f} | {ap['metrics/mAP50-95(B)']:.4f} | {ind}")
    lines+=['','독립성이 확인된 12종과 확인되지 않은 3종의 집계는 분리했다. 검출기가 15종 모두 평가되었지만, 3종의 독립 시험 요구가 해결됐다는 의미는 아니다.',
        '빈/퇴화 좌표가 있는 보스턴고사리 5장은 결과 기록을 유지하되 box 성능 계산에서는 제외했다. 정상적으로 정답 좌표가 있는 사진의 검출 실패는 분모에 포함했다.',
        '주석은 주로 지정한 두 잎의 box이며, 사진에 보이는 모든 잎을 빠짐없이 주석한 데이터가 아니다.','',
        '재현 및 원자료',
        '각 단계 protocol.json / run_lock.json: 고정 설정 및 입력·코드 해시',
        '각 단계 summary.json: 상세 지표와 제한점',
        '02/03 results/: 사진·잎별 예측, 3개 범주 혼동행렬, 그룹 bootstrap 신뢰구간',
        '03 results/comparison.json: 동일 표본 대조 결과 및 paired 신뢰구간',
        '04 species/: 사진별 예측과 좌표, confidence=0.25 고정 기준 정밀도·재현율, 단계별 검증','']
    target=ROOT/'RESULTS_15종_4개실험.txt';target.write_text('\n'.join(lines))
    write(ROOT/'suite_summary.json',{'completed_utc':stamp(),'all_four_computations_completed':True,
        'detector_independence_verified_all_15':False,'detector_independence_verified_species':12,
        'remaining_detector_independence_species':['03','13','15'],
        'report_path':str(target),'report_sha256':sha(target),
        'summary_paths':{k:str(ROOT/k/('results' if k in STAGES.values() else '')/'summary.json') for k in loaded}})
    print('SUITE_REPORT_WRITTEN',target,flush=True)

if __name__=='__main__':main()
