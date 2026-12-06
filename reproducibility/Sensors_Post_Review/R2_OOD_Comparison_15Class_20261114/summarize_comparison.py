"""Report all prespecified test results; no settings are selected here."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.cache/matplotlib'))
import json, hashlib
from collections import Counter
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ratio(a,b):return float(a/b) if b else None
def pct(x):return 'undefined' if x is None else f'{100*x:.2f}%'
def wilson(a,n):
    if not n:return None
    z=1.959963984540054;p=a/n;d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,float(mid-half)),min(1.,float(mid+half))]
def auc(y,s):
    ranks=rankdata(s,method='average');n1=int(y.sum());n0=len(y)-n1
    return float((ranks[y].sum()-n1*(n1+1)/2)/(n1*n0))
def metrics(y,c,a):
    nt=int(y.sum());nn=int((~y).sum());ta=int((y&a).sum());nr=int((~y&~a).sum())
    ca=int((y&a&c).sum());errors=int((y&~c).sum());blocked=int((y&~c&~a).sum())
    return {'target_accepted_n':ta,'target_n':nt,'non_target_rejected_n':nr,'non_target_n':nn,
        'correct_accepted_targets_n':ca,'original_target_errors_n':errors,'blocked_target_errors_n':blocked,
        'target_acceptance':ratio(ta,nt),'non_target_rejection':ratio(nr,nn),
        'accepted_target_accuracy':ratio(ca,ta),'target_errors_blocked':ratio(blocked,errors),
        'correct_accepted_target_yield':ratio(ca,nt)}

def main():
    protocol=read(HERE/'frozen_protocol.json');settings=read(HERE/'calibration/selected_settings.json')
    done=read(HERE/'test/completed.json')
    assert done['settings_sha256']==sha(HERE/'calibration/selected_settings.json')
    assert done['frozen_protocol_sha256']==sha(HERE/'frozen_protocol.json')
    rows=[json.loads(s) for s in (HERE/'test/per_image_scores_and_decisions.jsonl').read_text().splitlines()]
    y=np.array([r['group']=='target' for r in rows]);c=np.array([r['original_species_prediction_correct'] is True for r in rows])
    assert len(rows)==546 and y.sum()==239 and (~y).sum()==307
    assert len(set(r['id'] for r in rows))==546
    # The manifest has unique observation identifiers; bootstrap images therefore equals observation sampling.
    obs=[r['observation_key'] for r in rows]
    assert all(obs) and len(set(obs))==546
    methods={
        'MSP_original':{'label':'MSP: original threshold','score_key':'msp_score','accept_key':'accepted_original_msp','threshold':.9475},
        'MSP_calibrated':{'label':'MSP: new calibration','score_key':'msp_score','accept_key':'accepted_calibrated_msp','threshold':settings['msp']['threshold']},
        'Energy':{'label':'Energy (post-hoc)','score_key':'energy_score','accept_key':'accepted_energy','threshold':settings['energy']['threshold']},
        'ODIN':{'label':'ODIN','score_key':'odin_score','accept_key':'accepted_odin','threshold':settings['odin']['threshold']}}
    scores={k:np.array([r[v['score_key']] for r in rows]) for k,v in methods.items()}
    accepted={k:np.array([r[v['accept_key']] for r in rows]) for k,v in methods.items()}
    output={}
    for k,v in methods.items():
        assert np.array_equal(accepted[k],scores[k]>=v['threshold'])
        a=auc(y,scores[k]);assert abs(a-roc_auc_score(y,scores[k]))<1e-12
        output[k]={**v,'auroc':a,**metrics(y,c,accepted[k])}
    old=output['MSP_original']
    assert [old[x] for x in ['target_accepted_n','correct_accepted_targets_n','non_target_rejected_n','blocked_target_errors_n']]==[108,95,244,86]
    rng=np.random.default_rng(20261114);ti=np.flatnonzero(y);ni=np.flatnonzero(~y)
    rate_keys=['target_acceptance','non_target_rejection','accepted_target_accuracy','target_errors_blocked','correct_accepted_target_yield']
    boot={k:{q:[] for q in ['auroc',*rate_keys]} for k in methods}
    # Paired stratified bootstrap: identical sampled IDs for every method in each replicate.
    for b in range(2000):
        idx=np.r_[rng.choice(ti,len(ti),replace=True),rng.choice(ni,len(ni),replace=True)]
        by=y[idx];bc=c[idx]
        for k in methods:
            bm=metrics(by,bc,accepted[k][idx]);boot[k]['auroc'].append(auc(by,scores[k][idx]))
            for q in rate_keys:boot[k][q].append(bm[q])
    for k in methods:
        output[k]['bootstrap_ci95']={q:np.quantile(np.array([x for x in vals if x is not None]),[.025,.975]).tolist() for q,vals in boot[k].items()}
        v=output[k]
        # Supplemental intervals avoid interpreting a degenerate 100%-bootstrap interval as certainty.
        v['supplemental_wilson_ci95']={
            'target_acceptance':wilson(v['target_accepted_n'],v['target_n']),
            'non_target_rejection':wilson(v['non_target_rejected_n'],v['non_target_n']),
            'accepted_target_accuracy':wilson(v['correct_accepted_targets_n'],v['target_accepted_n']),
            'target_errors_blocked':wilson(v['blocked_target_errors_n'],v['original_target_errors_n']),
            'correct_accepted_target_yield':wilson(v['correct_accepted_targets_n'],v['target_n'])}
    differences={}
    for x,z in [('Energy','MSP_calibrated'),('ODIN','MSP_calibrated'),('ODIN','Energy')]:
        vals=np.array(boot[x]['auroc'])-np.array(boot[z]['auroc'])
        differences[f'{x}_minus_{z}']={'estimate':output[x]['auroc']-output[z]['auroc'],
            'paired_bootstrap_ci95':np.quantile(vals,[.025,.975]).tolist()}
    classwise={}
    for name in sorted(set(r['class_key'] for r in rows if r['group']=='target')):
        ix=np.array([r['group']=='target' and r['class_key']==name for r in rows]);n=int(ix.sum())
        classwise[name]={k:{'n':n,'accepted':int((a&ix).sum()),'correct_accepted':int((a&ix&c).sum()),
            'target_acceptance':ratio(int((a&ix).sum()),n),
            'accepted_target_accuracy':ratio(int((a&ix&c).sum()),int((a&ix).sum()))} for k,a in accepted.items()}
    ntwise={}
    for name in sorted(set(r['class_key'] for r in rows if r['group']=='nontarget')):
        ix=np.array([r['group']=='nontarget' and r['class_key']==name for r in rows]);n=int(ix.sum())
        ntwise[name]={k:{'n':n,'rejected':int((~a&ix).sum()),'rejection_rate':ratio(int((~a&ix).sum()),n)} for k,a in accepted.items()}
    cal=read(HERE/'calibration_manifest.json');cy=np.array([r['group']=='target' for r in cal['records']])
    cal_scores=np.load(HERE/'calibration/all_scores.npz')
    calibration_summary={'n':len(cy),'targets':int(cy.sum()),'non_targets':int((~cy).sum()),
        'target_class_counts':dict(Counter(r['class_key'] for r in cal['records'] if r['group']=='target')),
        'non_target_class_counts':dict(Counter(r['class_key'] for r in cal['records'] if r['group']=='nontarget')),
        'auroc':{k:auc(cy,cal_scores[s]) for k,s in [('MSP','msp'),('Energy','energy'),('ODIN',settings['odin']['column'])]},
        'selected_settings':settings}
    missing=sorted(set(classwise)-set(calibration_summary['target_class_counts']))
    assert not missing and len(calibration_summary['target_class_counts'])==15
    assert min(calibration_summary['target_class_counts'].values())>=5
    assert len(cy)==205 and cy.sum()==104 and (~cy).sum()==101
    calibration_summary['coverage']='All 15 target classes, five to ten images per class'
    calibration_summary['prior_images_retained']=185
    calibration_summary['new_images_added']=20
    calibration_summary['new_source_counts']=cal['supplement_source_counts']
    report={'study':'Additional paired comparison on fixed external PlantCLEF-derived test set',
        'test':{'n':546,'targets':239,'target_classes':len(classwise),'non_targets':307,'non_target_classes':len(ntwise),
            'original_species_top1_correct':int((y&c).sum()),'original_species_top1_accuracy':ratio(int((y&c).sum()),239),
            'fallback_count':sum(r['fallback_used'] for r in rows),'unique_observations':len(set(obs)),
            'ODIN_perturbed_species_argmax_changes':sum(r['odin_perturbed_argmax_changed'] for r in rows)},
        'calibration':calibration_summary,'methods':output,'paired_auroc_differences':differences,
        'classwise_targets':classwise,'classwise_non_targets':ntwise,
        'bootstrap':{'replicates':2000,'seed':20261114,'strata':'target versus non-target','unit':'unique observation/image',
            'paired':True,'interval':'percentile 95%; conditional on this curated cohort and fixed fitted settings'},
        'limitations':[
            'The exact original 446-image historical non-target subset has not been reconstructed; no comparison on that historical cohort is claimed.',
            'Calibration covers all 15 target classes but remains small and unbalanced, with 104 targets and five to ten images per class.',
            'All 185 earlier calibration images were retained. Twenty fresh images were added in fixed source order after visibility screening by the assistant before their scores were computed. Source labels were not independently expert-verified.',
            'The supplement contains six PlantCLEF images and 14 iNaturalist research-grade images, introducing source variation into calibration.',
            'Prior 12-class MSP, Energy and ODIN test results were already known. This is a follow-up all-class coverage expansion, not a newly blinded benchmark.',
            'Source image, pixel, observation and perceptual near-duplicate audits found no calibration-test matches under the recorded checks; physical plant identity cannot be independently guaranteed.',
            'Post-hoc Energy and the prespecified finite ODIN grid were evaluated. No Energy fine-tuning or exhaustive ODIN optimization was performed.',
            'A calibration non-target false-acceptance rate below 3% does not guarantee that rate on test data.',
            'All methods retain the same original species argmax; comparison isolates rejection gates. This does not evaluate moisture diagnosis or biological validity of watering recommendations.',
            'Reported execution times include implementation and graph setup overhead; they are not production latency benchmarks.'
            ,'Any observed 100% accepted-target accuracy does not establish perfect reliability. Percentile bootstrap intervals are degenerate at the boundary; supplemental Wilson intervals are supplied for these proportions.'
        ],
        'integrity':{'test_settings_frozen_before_test':True,'weights_unchanged':True,'test_manifest_unchanged':True,
            'all_test_images_retained':True,'original_MSP_counts_reproduced':True,
            'calibration_completed_sha256':sha(HERE/'calibration/completed.json'),'test_completed_sha256':sha(HERE/'test/completed.json')},
        'references':protocol['references']}
    write(HERE/'comparison_results.json',report)
    np.savez_compressed(HERE/'paired_bootstrap_samples.npz',**{k+'__'+q:np.array(vals,dtype=float) for k,dd in boot.items() for q,vals in dd.items()})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(7.4,6.2))
    colors={'MSP_calibrated':'#2563A6','Energy':'#C26C16','ODIN':'#278066'}
    for k in ['MSP_calibrated','Energy','ODIN']:
        fpr,tpr,_=roc_curve(y,scores[k]);lo,hi=output[k]['bootstrap_ci95']['auroc']
        ax.plot(fpr,tpr,color=colors[k],lw=2,label=f"{k.replace('_calibrated','')}: AUROC {output[k]['auroc']:.3f} [{lo:.3f}, {hi:.3f}]")
        ax.scatter(1-output[k]['non_target_rejection'],output[k]['target_acceptance'],color=colors[k],s=65,marker='o',edgecolors='white',zorder=5)
    ax.scatter(1-old['non_target_rejection'],old['target_acceptance'],s=110,marker='*',color=colors['MSP_calibrated'],edgecolors='black',lw=.7,zorder=6,label='Original MSP threshold 0.9475')
    ax.plot([0,1],[0,1],ls='--',color='#888888',lw=1)
    ax.set(xlabel='Non-target false acceptance rate',ylabel='Target acceptance rate',xlim=(0,1),ylim=(0,1),title='Non-target rejection: fixed external test set')
    ax.grid(alpha=.18);ax.legend(loc='lower right',fontsize=9)
    fig.text(.5,.015,'Test: 239 targets + 307 non-targets. Calibration: 205 images, all 15 target classes.\nDots: calibration-selected thresholds. AUROC CIs: 2,000 paired bootstrap resamples.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,1));fig.savefig(HERE/'roc_comparison.png',dpi=220);plt.close(fig)
    lines=['PhytoAssist: 설정용 자료 15종 전체 포함 — MSP / Energy / ODIN 재비교 결과',
        '실행일: 2026-11-14. 이 파일은 실제 측정 결과이며, 임계값을 시험 결과에 맞춰 바꾸지 않았다.','',
        '1. 기존 446장 추적',
        'Drive dataset_for_roc의 30개 수집 범주와 최소 1,475개 이미지 파일은 확인했다. 그러나 그중 논문에 사용된 정확한 446장의 명단·최종 선택 로그는 찾지 못했다.',
        '현재 수집 폴더 전체를 과거 446장과 동일하다고 보고하지 않는다. 이번 비교는 기존 외부 시험 546장에 대한 별도 실험이다.','',
        '2. 비교 조건',
        '기존 plant_detector_yolo_v22와 mobilenet_plant_classifier_final_v2를 그대로 사용했다. 첫 번째 검출 상자에 10% 여백을 더한 crop을 사용하고 검출 실패 시 전체 이미지를 사용했다. 모든 방법에 동일한 입력과 원래 종 예측을 적용했다.',
        '시험 자료는 변경 없이 대상 239장(15개 클래스) + 비대상 307장(28개 분류군), 총 546장이다. 기존 임계값 0.9475의 개별 결정과 집계 결과가 재현됨을 확인했다.',
        '설정용 자료는 대상 104장(15개 클래스 모두 포함) + 비대상 101장(25개 분류군), 총 205장이다. 종별로 5~10장을 확보했다. 기존 185장을 모두 유지하고 새 사진 20장만 추가했다.',
        '추가 사진은 벵갈고무나무 5장, 테이블야자 5장, 호접란 5장, 금전수 4장, 부레옥잠 1장이다. 새 사진의 모델 점수를 확인하기 전에 선별·목록 확정을 완료했으며, 기존 검토 사진 및 시험 자료와 겹치는 파일·관찰 기록·유사 이미지가 없는지 검사했다.',
        '새 사진 20장 중 6장은 PlantCLEF, 14장은 iNaturalist의 연구 등급(research-grade) 관찰 자료다. 종 표기는 원출처 메타데이터에 근거하며 독립적인 식물학 전문가 확인을 거친 것은 아니다. 저자가 이전에 제외한 사진을 다시 사용하지 않았다.',
        '15종이 모두 포함되지만, 설정용 자료는 여전히 작고 종별 수가 불균형하며 일부 추가 사진의 출처도 다르다.',
        '세 방법의 새 임계값은 동일하게 설정용 비대상 오수용률 <3%에서 대상 수용률을 최대로 하는 지점으로 정했다. 시험 자료에서는 조절하지 않았다.',
        f"Energy는 T=1의 logsumexp(logits)를 대상 점수로 사용했다. ODIN은 설정용 AUROC 기준 T={settings['odin']['temperature']}, epsilon={settings['odin']['epsilon_rgb_0_1']} (RGB [0,1] 기준)를 선택했다.",'',
        '3. 시험 결과',
        '방법 | AUROC (95% CI) | 대상 수용률 | 비대상 거부율 | 수용된 대상의 종 정확도 | 종 오분류 차단률 | 올바르게 수용된 대상/전체 대상']
    for k,v in output.items():
        lo,hi=v['bootstrap_ci95']['auroc']
        lines.append(f"{k} | {v['auroc']:.4f} ({lo:.4f}–{hi:.4f}) | {pct(v['target_acceptance'])} ({v['target_accepted_n']}/239) | {pct(v['non_target_rejection'])} ({v['non_target_rejected_n']}/307) | {pct(v['accepted_target_accuracy'])} ({v['correct_accepted_targets_n']}/{v['target_accepted_n']}) | {pct(v['target_errors_blocked'])} ({v['blocked_target_errors_n']}/99) | {pct(v['correct_accepted_target_yield'])} ({v['correct_accepted_targets_n']}/239)")
    lines+=['','4. AUROC의 쌍별 차이 (95% CI)']
    for k,v in differences.items():
        lo,hi=v['paired_bootstrap_ci95'];lines.append(f"{k}: {v['estimate']:.4f} ({lo:.4f}–{hi:.4f})")
    lines+=['','5. 해석 시 주의',
        'AUROC는 특정 임계값 하나와 무관한 대상·비대상 순위 구분 성능이다. 값이 0.5이면 무작위 순위 수준이다.',
        '기존 MSP 0.9475와 새로 설정한 세 방법의 운영점은 별도로 구분한다. 새 MSP도 함께 비교해야 방법 차이와 임계값 차이를 혼동하지 않는다.',
        '높은 거부율이나 높은 수용 후 정확도는 적은 수용 건수와 함께 해석해야 한다. 신뢰구간은 이 선별된 표본과 고정 설정에 조건부이며, 보편적 실사용 성능을 보증하지 않는다.',
        '수용된 대상 정확도가 100%인 경우도 해당 관측 표본에서의 결과이다. 경계값에서 bootstrap 구간이 100–100%로 퇴화하는 문제를 피하도록 비율의 Wilson 구간도 JSON에 추가했다.',
        '이전 12종 설정용 자료를 사용한 세 방법의 시험 결과를 이미 본 상태에서, 사용자의 15종 전체 포함 요청에 따라 보완한 후속 분석이다. 완전히 새로운 맹검 시험으로 표현하지 않는다.',
        'ODIN은 한정된 사전 설정 후보를 비교했고 Energy는 추가 학습 없는 점수만 적용했다. 두 방법 전체의 한계를 일반화할 수 없다.',
        '전체 규약·설정·모델 해시·이미지별 점수·분류군별 집계와 신뢰구간은 JSON 파일에 보존했다.','',
        '6. 자료',
        '원본 후보 폴더: https://drive.google.com/drive/folders/1PQS96MiGv_MdxK1zrvR4hViLuxFGgPMz',
        'ODIN: https://arxiv.org/abs/1706.02690',
        'Energy: https://arxiv.org/abs/2010.03759']
    (HERE/'PhytoAssist_OOD_Comparison_Results.txt').write_text('\n'.join(lines)+'\n')
    coverage=['15종 설정용/시험용 대상 이미지 수','종 | 설정용 | 시험용']
    original_manifest=read(HERE.parent/'PlantCLEF_Evaluation_20261111/evaluation_manifest.json')
    for item in original_manifest['classes']:
        key=item['key'];coverage.append(f"{item['training_name_nfc']} | {calibration_summary['target_class_counts'][key]} | {classwise[key]['MSP_original']['n']}")
    coverage+=['','설정용 대상 총 104장 + 비대상 101장 = 205장','시험용 대상 총 239장 + 비대상 307장 = 546장','이전 설정용 사진 185장 전부 유지, 새 사진 20장 추가. 시험 사진 변경 없음.']
    (HERE/'All_15_Class_Coverage.txt').write_text('\n'.join(coverage)+'\n')
    detail=['15종별 시험 결과','각 방법 표기는 수용 수/시험 수, 그리고 수용한 대상 중 정답 수/수용 수이다.',
        '종 | 기존 MSP 0.9475 | 새 MSP | Energy | ODIN']
    for item in original_manifest['classes']:
        key=item['key'];parts=[item['training_name_nfc']]
        for method in ['MSP_original','MSP_calibrated','Energy','ODIN']:
            v=classwise[key][method]
            parts.append(f"수용 {v['accepted']}/{v['n']}, 정답 {v['correct_accepted']}/{v['accepted']}" if v['accepted'] else f"수용 0/{v['n']}, 수용 후 정확도 정의 불가")
        detail.append(' | '.join(parts))
    (HERE/'Per_Class_Test_Results.txt').write_text('\n'.join(detail)+'\n')
    print(json.dumps({'test':report['test'],'methods':{k:{q:v[q] for q in ['auroc','target_accepted_n','non_target_rejected_n','correct_accepted_targets_n','accepted_target_accuracy','blocked_target_errors_n']} for k,v in output.items()},'paired_auroc_differences':differences},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
