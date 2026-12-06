from runtime_common import *
import numpy as np, html
from collections import defaultdict,Counter
from PIL import Image,ImageDraw

def avg(values):
    values=[float(x) for x in values if x is not None]
    return float(np.mean(values)) if values else None

def summarize_occlusion():
    root=ROOT/'D_annotation_occlusion';selected=rows(ROOT/'mask_sample_manifest.jsonl')
    counts={r['source_id']:len(r['crop_ids']) for r in selected}
    scores=[];overlaps=[];completed=[]
    for kind in ['holdout','random','original']:
        for p in sorted((root/'models'/kind).glob('*/completed.json')):
            completed.append(str(p.parent.relative_to(root)))
            scores += [{**r,'kind':kind} for r in rows(p.parent/'crop_predictions.jsonl')]
            overlaps += [{**r,'kind':kind} for r in rows(p.parent/'cam_overlap.jsonl')]
    buckets=defaultdict(list)
    for r in scores:buckets[(r['kind'],r['condition'],r['source_id'])].append(r)
    sources=[]
    for (kind,condition,sid),rr in sorted(buckets.items()):
        if len(rr)!=counts[sid]:continue
        p=np.mean([r['probabilities'] for r in rr],axis=0);r=rr[0];y=r['label_index']
        sources.append({'kind':kind,'condition':condition,'source_id':sid,'species_code':r['species_code'],'group':r['group'],'label_index':y,
             'prediction_index':int(p.argmax()),'correct':bool(p.argmax()==y),'probabilities':p.tolist(),
             'reference_margin':float(p[y]-np.max(np.delete(p,y))),
             'mean_fixed_baseline_logit_change':float(np.mean([x['fixed_baseline_prediction_logit_change'] for x in rr]))})
    baseline={(r['kind'],r['source_id']):r for r in sources if r['condition']=='original_none'}
    result=[];by_species=[]
    def condition_stats(kind,cond,rr):
        bb=[baseline[(kind,r['source_id'])] for r in rr]
        acc=avg(r['correct'] for r in rr);base=avg(r['correct'] for r in bb)
        return {'kind':kind,'condition':cond,'sources':len(rr),'complete_leaf_coverage_required':True,
            'accuracy':acc,'matched_baseline_accuracy':base,'accuracy_difference':acc-base,
            'reference_margin_change':avg(r['reference_margin']-b['reference_margin'] for r,b in zip(rr,bb)),
            'prediction_change_rate':avg(r['prediction_index']!=b['prediction_index'] for r,b in zip(rr,bb)),
            'mean_fixed_baseline_logit_change':avg(r['mean_fixed_baseline_logit_change'] for r in rr)}
    for kind in ['holdout','random','original']:
        for cond in sorted({r['condition'] for r in sources if r['kind']==kind}):
            rr=[r for r in sources if r['kind']==kind and r['condition']==cond]
            result.append({**condition_stats(kind,cond,rr),'selected_sources':180})
            for code in sorted({r['species_code'] for r in rr}):
                by_species.append({**condition_stats(kind,cond,[r for r in rr if r['species_code']==code]),'species_code':code,'selected_sources':12})
    overlap_summary=[]
    for kind in ['holdout','random','original']:
        for target in ['predicted','reference']:
            rr=[r for r in overlaps if r['kind']==kind and r['target']==target]
            groups=defaultdict(list)
            for r in rr:groups[r['source_id']].append(r)
            photo_means=[{key:avg(r[key] for r in g) for key in ['cam_mass_in_annotation','area_enrichment','annotated_area_fraction']} for g in groups.values()]
            overlap_summary.append({'kind':kind,'target':target,'crop_maps':len(rr),'zero_maps':sum(r['zero_map'] for r in rr),'source_photos':len(groups),
                'photo_mean_mass_in_annotation':avg(x['cam_mass_in_annotation'] for x in photo_means),
                'photo_mean_area_enrichment':avg(x['area_enrichment'] for x in photo_means),'photo_mean_annotated_area':avg(x['annotated_area_fraction'] for x in photo_means)})
    save(root/'summary.json',{'status':'complete_annotation_supplement' if len(completed)==75 else 'partial','models_completed':len(completed),
         'scope':'annotated leaf/envelope versus outside annotation; complement may contain other plant tissue',
         'exhaustive_background_masks_human_verified':False,'conditions':result,'conditions_by_species':by_species,'cam_overlap':overlap_summary})
    save_rows(root/'source_predictions.jsonl',sources)
    return result,overlap_summary,len(completed)

def main():
    out=ROOT/'results';out.mkdir(exist_ok=True)
    samples=rows(ROOT/'cam_sample_manifest.jsonl');crops={r['crop_id']:r for r in rows(DATA/'manifests/crops.jsonl')}
    cards={cid:{'crop_id':cid,'source_id':s['source_id'],'species_code':s['species_code'],'plant_name':s['plant_name'],
                'place':s['place'],'date':s['date'],'label_index':s['label_index'],'group':s['group'],
                'src':os.path.relpath(crops[cid]['crop_path'],out),'models':{}} for s in samples for cid in s['crop_ids']}
    complete=Counter();sanity_data=[];checks=[]
    for kind in ['holdout','random','original']:
        for comp in sorted((ROOT/'BC_models'/kind).glob('*/completed.json')):
            complete[kind]+=1;info=json.loads(comp.read_text());checks.append(info)
            z=np.load(comp.parent/'cams.npz');masks={cid:m for cid,m in zip(z['crop_ids'].tolist(),z['maps'])}
            for r in rows(comp.parent/'cam_metadata.jsonl'):
                raw=masks[r['crop_id']].transpose(2,0,1)
                peaks=raw.max(axis=(1,2))
                display=np.divide(raw,peaks[:,None,None],out=np.zeros_like(raw),where=peaks[:,None,None]>0)
                cards[r['crop_id']]['models'][kind]={'prediction_index':r['prediction_index'],'probabilities':r['probabilities'],
                    'maps':np.round(display,6).tolist(),'raw_max_by_class':peaks.astype(float).tolist(),'normalization':'per map max for display only','zero':r['map_zero_by_class']}
            sanity_data += [{**r,'kind':kind,'model_id':comp.parent.name} for r in json.loads((comp.parent/'sanity_checks.json').read_text())]
    # Use exactly the same hash-selected crop per setup in all three families.
    # Random folds each produced a local candidate; retain the global candidate.
    sanity_groups=defaultdict(list)
    for r in cards.values():sanity_groups[r['group']].append(r['crop_id'])
    sanity_ids={min(ids,key=lambda cid:hashlib.sha256(('sanity|'+cid).encode()).hexdigest()) for ids in sanity_groups.values()}
    raw_sanity_counts=Counter((r['kind'],r['stage']) for r in sanity_data)
    sanity_data=[r for r in sanity_data if r['crop_id'] in sanity_ids]
    save(out/'matched_sanity_checks.json',{'selection':'minimum SHA256(sanity|crop_id) per setup in the frozen CAM sample; same 90 crops for every family','crop_ids':sorted(sanity_ids),'results':sanity_data})
    sanity_summary=[]
    for kind in ['holdout','random','original']:
        for stage in ['head_randomized','head_and_last_block_randomized']:
            rr=[r for r in sanity_data if r['kind']==kind and r['stage']==stage]
            sanity_summary.append({'kind':kind,'stage':stage,'maps':len(rr),'raw_per_model_candidates':raw_sanity_counts[(kind,stage)],'zero_or_undefined':sum(r['spearman'] is None for r in rr),
                 'mean_spearman':avg(r['spearman'] for r in rr),'median_spearman':float(np.median([r['spearman'] for r in rr if r['spearman'] is not None])) if any(r['spearman'] is not None for r in rr) else None,
                 'mean_normalized_l1':avg(r['normalized_l1'] for r in rr)})
    cam_summary={'models_completed':dict(complete),'sample_sources':450,'sample_crops':895,'sanity':sanity_summary,
       'forward_parity_verified':len(checks),'zero_maps_by_kind':{k:sum(sum(v['zero']) for r in cards.values() for kk,v in r['models'].items() if kk==k) for k in ['holdout','random','original']}}
    save(out/'cam_summary.json',cam_summary)
    data={'labels':LABELS,'cards':list(cards.values()),'names':{s['species_code']:s['plant_name'] for s in samples}}
    (out/'cam_data.js').write_text('window.CAM_DATA='+json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')+';\n')
    template=Path(__file__).with_name('cam_viewer_template.html').read_text();(out/'cam_viewer.html').write_text(template)
    # Deterministic all-species overview: first selected photo per setup, first crop.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for code in [f'{i:02d}' for i in range(1,16)]:
        chosen=[]
        for place in ['L','B']:
            for label in range(3):
                group=[s for s in samples if s['species_code']==code and s['place']==place and s['label_index']==label]
                s=sorted(group,key=lambda x:hashlib.sha256(('panel|'+x['source_id']).encode()).hexdigest())[0];chosen.append(cards[s['crop_ids'][0]])
        fig,axes=plt.subplots(6,4,figsize=(10,16))
        fig.subplots_adjust(left=.025,right=.99,top=.93,bottom=.02,wspace=.12,hspace=.32)
        for row,r in enumerate(chosen):
            im=np.asarray(Image.open(crops[r['crop_id']]['crop_path']).convert('RGB'))
            axes[row,0].imshow(im);axes[row,0].set_title(f'{r["place"]} {LABELS[r["label_index"]]}\n{r["date"]}',fontsize=8)
            for col,kind in enumerate(['holdout','random','original'],1):
                ax=axes[row,col];ax.imshow(im)
                if kind in r['models']:
                    m=r['models'][kind];pred=m['prediction_index'];raw=np.array(m['maps'][pred]);mx=raw.max()
                    if mx>0:ax.imshow(raw/mx,cmap='jet',alpha=.42,vmin=0,vmax=1,extent=(-.5,223.5,223.5,-.5),interpolation='bilinear')
                    ax.set_title(f'{kind}: {LABELS[pred]}\np={m["probabilities"][pred]:.3f}'+(' | zero CAM' if mx==0 else ''),fontsize=8)
                else:ax.set_title(kind+': pending',fontsize=8)
            for ax in axes[row]:ax.axis('off')
        fig.suptitle(f'{code} {NAMES[int(code)-1]} | Predicted-class Grad-CAM\nFixed examples, not selected by correctness; each map normalized separately',fontsize=10,y=.99)
        fig.savefig(out/(code+'_cam_panel.jpg'),dpi=125);plt.close(fig)
    condition_rows,overlap_rows,dcount=summarize_occlusion()
    a=json.loads((ROOT/'A_probabilities/summary.json').read_text());bp=ROOT/'B_geometry/summary.json';b=json.loads(bp.read_text()) if bp.exists() else None
    sensitivity=[]
    if b:
        matched=[r for r in b['results'] if r['matched_date_view_supplement'].get('available')]
        for title,key,records in [
            ('전체 개발 사진을 소스 참조로 사용','all_source_development_supplement',b['results']),
            ('날짜·시점 공통 범위가 있는 모델: 원래 비교','primary_date_balanced',matched),
            ('같은 모델: 공통 날짜·시점으로 제한','matched_date_view_supplement',matched)]:
            rr=[r[key] for r in records if r[key].get('available')]
            sensitivity.append({'label':title,'models':len(rr),'model_ids':[r['model_id'] for r in records],
                **{f:avg(r[f] for r in rr) for f in ['shared_translation_residual_ratio','mean_pair_direction_cosine','source_separation_over_within_rms','target_separation_over_within_rms']},
                'smallest_source_class_n':min((r['minimum_class_source_n'] for r in rr),default=None),
                'smallest_target_class_n':min((r['minimum_class_target_n'] for r in rr),default=None)})
    combined={'execution_status':'complete_for_available_annotations' if complete==Counter({'holdout':30,'random':30,'original':15}) and b and b['models']==30 and dcount==75 else 'partial',
          'selected_source_photos':a['selected_photos'],'scored_source_photos':a['scored_photos'],'unscored_selected_photos':a['unscored_selected_photos'],
          'A_equal_species_environment_means':a['equal_species_environment_means'],'B_models':b['models'] if b else 0,
          'B_descriptive_means':b['descriptive_means'] if b else None,'B_sensitivity':sensitivity,'C':cam_summary,'D_annotation_models':dcount,
          'D_conditions':condition_rows,'D_cam_overlap':overlap_rows,
          'remaining_evidence_requirement':'Full leaf/other-plant/background masks with human verification are unavailable; annotation-complement results must not be called pure background tests.'}
    save(out/'combined_summary.json',combined)
    fmt=lambda v: '—' if v is None else f'{v:.3f}'
    table=[]
    for code in [f'{i:02d}' for i in range(1,16)]:
        vals={k:[r for r in a['cells'] if r['species_code']==code and r['kind']==k] for k in ['holdout','random']}
        bg=[r['primary_date_balanced'] for r in b['results'] if r['species_code']==code] if b else []
        table.append('<tr><td>'+html.escape(data['names'][code])+'</td>'+''.join('<td>'+fmt(v)+'</td>' for v in [avg(r['macro_ovr_auroc'] for r in vals['random']),avg(r['macro_ovr_auroc'] for r in vals['holdout']),avg(r['shared_translation_residual_ratio'] for r in bg),avg(r['mean_pair_direction_cosine'] for r in bg)])+f'<td><a href="{code}_cam_panel.jpg">CAM</a></td></tr>')
    dtable=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['kind'],r['condition'],r['sources'],f"{100*r['accuracy']:.1f}%",f"{100*r['accuracy_difference']:+.1f} pp",fmt(r['reference_margin_change']),fmt(r['mean_fixed_baseline_logit_change']),f"{100*r['prediction_change_rate']:.1f}%"])+'</tr>' for r in condition_rows)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>PhytoAssist 분포 및 Grad-CAM 분석</title><style>body{font:16px system-ui;margin:36px auto;max-width:1200px;padding:0 22px;color:#183047;line-height:1.65}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{border-bottom:1px solid #d5dde5;padding:8px;text-align:left}th{background:#edf3f8}a{color:#0967a7}img{max-width:100%}.note{background:#f0f5f8;padding:18px;border-radius:8px}code{font-size:13px}</style><h1>PhytoAssist 분포·Grad-CAM 분석</h1>'''
    page+=f'<p>상태: <b>{combined["execution_status"]}</b> · 예측 점수 24,705사진 · 특징 분포 {combined["B_models"]}/30모델 · CAM {sum(complete.values())}/75모델 · 가림 대조 {dcount}/75모델</p>'
    page+='<p><a href="cam_viewer.html">895개 잎의 CAM 비교 보기</a> · <a href="combined_summary.json">전체 수치 JSON</a> · <a href="../analysis_plan.md">실행 전 고정한 분석 설계</a></p>'
    page+='<div class="note">관수처리 범주에 대한 사후 설명 분석이다. 순수한 환경 효과, 누수 부재 또는 생리적 수분 상태 인식을 입증하는 시험이 아니다. 같은 모델의 특징 공간에서 비교했고, 타깃 정답을 이용해 모델이나 예측을 바꾸지 않았다.</div>'
    if combined['execution_status']=='complete_for_available_annotations':
        original_conditions={r['condition']:r for r in condition_rows if r['kind']=='original'}
        oc=next(r for r in overlap_rows if r['kind']=='original' and r['target']=='predicted')
        leaf=original_conditions['equal_annotation_mean'];outside=original_conditions['equal_complement_mean']
        leaf_blur=original_conditions['equal_annotation_blur'];outside_blur=original_conditions['equal_complement_blur']
        page+='<h2>이번 분석으로 답변할 수 있는 범위</h2><p><b>환경에 따른 분포 변화와 잎 영역에 대한 반응은 관찰됐지만, “같은 수분 패턴이 조금 이동했을 뿐”이라는 설명을 전체 결과가 뒷받침하지는 않는다.</b> 범주별 특징의 상대적 배치도 달라졌으며, 처리 범주 구분이 남는 정도는 종에 따라 다르다.</p>'
        page+=f'<p>원래 논문 모델에서 예측 범주 CAM 질량의 평균 {100*oc["photo_mean_mass_in_annotation"]:.1f}%가 주석된 잎 영역에 있었다. 해당 영역의 평균 면적은 {100*oc["photo_mean_annotated_area"]:.1f}%다. 동일 면적을 평균색으로 가렸을 때 원래 예측 범주의 logit 변화는 잎 영역 {leaf["mean_fixed_baseline_logit_change"]:.2f}, 주석 바깥 {outside["mean_fixed_baseline_logit_change"]:.2f}였고, blur에서는 각각 {leaf_blur["mean_fixed_baseline_logit_change"]:.2f}, {outside_blur["mean_fixed_baseline_logit_change"]:.2f}였다. 이 표본에서 잎 영역을 가렸을 때 점수 감소가 더 컸지만, 바깥 영역의 영향도 나타났다. 아래 임의 위치 가림 대조와 종별 결과를 함께 제시한다.</p>'
        page+='<p>따라서 리뷰어에게는 환경 분리의 성능 저하를 보고하면서, 추가 분석에서 관찰한 범주별 분포 변화와 잎·주석 바깥 영역의 민감도를 설명할 수 있다. 환경 변화와 개체/설정 단서의 영향을 별도로 식별하지 못하므로, domain adaptation으로 해결됐다고 하거나 기존 99%가 생리적 수분 인식을 입증했다고 주장할 근거는 아니다.</p>'
    page+='<h2>전체 예측 점수</h2><p>아래는 15종 × 2개 시험 환경을 동일 가중한 평균이다. 기존 결과의 사진 수 가중 정확도와 집계 방식이 다르다. AUROC 0.5는 무작위 순위 수준의 기준이며, 여기서는 반복 관측의 독립성을 가정한 유의확률을 계산하지 않았다.</p><table><tr><th>분할</th><th>관수처리 범주 일치율</th><th>Macro F1</th><th>Macro OVR AUROC</th><th>참조 범주 margin</th></tr>'
    for kind,title in [('random','이미지 랜덤 분할 대조'),('holdout','환경 분리')]:
        r=a['equal_species_environment_means'][kind]
        page+=f'<tr><td>{title}</td><td>{100*r["accuracy"]:.2f}%</td><td>{r["macro_f1"]:.3f}</td><td>{r["macro_ovr_auroc"]:.3f}</td><td>{r["mean_reference_margin"]:.3f}</td></tr>'
    page+='</table><p>AUROC는 처리 범주에 따른 점수 순위 구분을 나타낸다. 점수 구조가 일부 남는다는 것과 정확한 범주를 선택한다는 것은 서로 다른 결과이다. 실제 잎의 수분 상태를 독립적으로 측정한 성능으로 해석하지 않는다.</p>'
    page+=f'<p>최초 선정 사진 {a["selected_photos"]:,}장 중 확률이 있는 {a["scored_photos"]:,}장을 분석했다. 미산출 {a["unscored_selected_photos"]}장은 수치 계산에서 제외된 상태를 별도로 기록했다.</p>'
    if b and b['models']==30:
        bm=b['descriptive_means']
        page+=f'<p>특징 공간에서 공통 평행이동을 제거한 뒤에도 범주별 중심 이동 제곱량의 평균 <b>{100*bm["shared_translation_residual_ratio"]:.1f}%</b>가 남았다. 세 범주 쌍의 상대 방향 cosine 평균은 <b>{bm["mean_pair_direction_cosine"]:.3f}</b>였다. 전체 분포 차이(MMD²)는 설명용 평행이동 전후 {bm["balanced_global_mmd2"]:.4f} → {bm["balanced_global_mmd2_after_descriptive_translation"]:.4f}로 줄었지만, 범주 간 배치까지 동일하게 유지된다는 뜻은 아니다. 이 수치는 정확도 저하의 원인별 기여율이 아니다.</p>'
    page+='<h2>예측 점수와 특징 구조</h2><p>종별 값은 두 환경 방향의 평균. AUROC는 범주별 one-vs-rest 평균이다. 이동 잔여 비율이 낮을수록 공통 평행이동이 중심 변화를 잘 요약한다. 방향 cosine은 세 범주 쌍의 상대 방향 유지 정도이며, 아래 값만으로 생리적 상태 인식을 판정하지 않는다.</p><table><tr><th>종</th><th>랜덤 AUROC</th><th>환경 분리 AUROC</th><th>공통 이동 잔여 비율</th><th>범주 쌍 방향 cosine</th><th>고정 예시</th></tr>'+''.join(table)+'</table><img src="../A_probabilities/all_species_scores.png">'
    page+='<h2>특징 분포 그림</h2><p>소스 validation에서 적합한 동일 PCA 좌표계를 사용했다. 오른쪽 평행이동 그림은 설명용이며 새로운 평가 성능이 아니다.</p><p>'+' · '.join(f'<a href="../B_geometry/{r["model_id"]}_pca.png">{r["model_id"]}</a>' for r in b['results'])+'</p>' if b else ''
    page+='<h3>소스 참조 자료와 날짜·시점 범위에 따른 보조 확인</h3><table><tr><th>비교</th><th>모델 수</th><th>이동 잔여 비율</th><th>방향 cosine</th><th>소스 구분/퍼짐</th><th>타깃 구분/퍼짐</th></tr>'
    for r in sensitivity:
        page+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['label'],r['models'],fmt(r['shared_translation_residual_ratio']),fmt(r['mean_pair_direction_cosine']),fmt(r['source_separation_over_within_rms']),fmt(r['target_separation_over_within_rms'])])+'</tr>'
    page+='</table><p>마지막 두 행은 같은 모델 집합을 비교한다. 관측 날짜·시점의 교집합이 없는 모델은 이 보조 비교에서 N/A다. 일부 범주에는 사진 3장만 남으므로 기술적 요약으로 해석한다. 구분/퍼짐은 범주 중심 간 거리 평균을 범주 내 RMS 퍼짐으로 나눈 값이며, 높은 값 자체가 생리적 스트레스 신호의 증거는 아니다.</p>'
    page+='<h2>Grad-CAM의 위치와 가중치 검사</h2><p>450사진의 895개 잎 crop을 고정 선정하고, 원래 논문 모델·환경 분리 모델·랜덤 대조 모델에 같은 입력을 적용했다. 아래 위치 통계는 그중 가림 실험의 180사진·355개 crop에 제공된 잎 다각형을 기준으로 계산했다. CAM을 사진별 최대값으로 표시하므로 다른 사진의 빨간색 진하기를 직접 비교하면 안 된다.</p><table><tr><th>모델</th><th>CAM 대상</th><th>주석 영역 내 질량</th><th>주석 면적 비율</th><th>면적 대비 집중도</th><th>0 CAM 수</th></tr>'
    for r in overlap_rows:
        page+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['kind'],r['target'],fmt(r['photo_mean_mass_in_annotation']),fmt(r['photo_mean_annotated_area']),fmt(r['photo_mean_area_enrichment']),str(r['zero_maps'])+'/'+str(r['crop_maps'])])+'</tr>'
    page+='</table><p>집중도 1은 주석 영역의 면적에 비례하는 질량 수준이다. 0 CAM은 질량 비율에서 N/A로 처리하고 개수를 남겼다. 잎에 집중해도 잎 모양·위치와 같은 개체 식별 단서를 활용할 수 있으므로, 이를 생리적 수분 인식의 증명으로 삼지 않는다.</p><table><tr><th>모델</th><th>무작위 초기화 범위</th><th>비교 CAM 수</th><th>Spearman 평균</th><th>정의 불가 수</th></tr>'
    for r in sanity_summary:
        page+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['kind'],r['stage'],r['maps'],fmt(r['mean_spearman']),r['zero_or_undefined']])+'</tr>'
    page+='</table><p>동일 입력·동일 CAM 대상 범주를 유지한 채 복사 모델의 가중치를 무작위화했다. 학습된 가중치에 설명 그림이 반응하는지를 보는 검사이며, 식물학적 정당성 검사는 아니다.</p>'
    page+='<h2>주석된 잎 영역 가림</h2><p><b>annotation</b>은 데이터셋이 표시한 잎/잎 윤곽 영역, <b>complement</b>는 그 바깥 영역이다. 바깥에 다른 잎·줄기가 포함될 수 있으므로 순수한 배경 제거 실험으로 해석하지 않는다. Δ일치율은 동일 사진 집합의 원본 출력 대비 변화다. 날짜와 setup을 기준으로 고정 선정한 180사진의 결과이므로 전체 24,705사진의 정확도와 직접 비교하지 않는다. equal 조건은 같은 픽셀 수를 가린 대조이다. mean은 소스 validation의 RGB 평균으로, blur는 고정된 Gaussian blur로 대체한다. 고정 logit은 원래 예측 범주의 가림 전후 점수 변화로, 음수이면 감소다.</p><table><tr><th>모델</th><th>가린 영역·대체법</th><th>사진 수</th><th>일치율</th><th>Δ일치율</th><th>Δ참조 margin</th><th>Δ고정 logit</th><th>예측 변경</th></tr>'+dtable+'</table>'
    page+='<p><a href="../D_annotation_occlusion/summary.json">모든 종별·조건별 가림 수치</a> · <a href="../D_annotation_occlusion/scope_before_execution.json">가림 분석의 범위와 구현 조건</a> · <a href="../D_annotation_occlusion/mask_review.html">주석 마스크 검토 화면</a></p><p>실험 입력·모델 해시, 출력 일치 검사와 재개용 완료 기록은 각 모델 폴더에 보관했다. <a href="verification.json">최종 검증 기록</a>에서 분석 완료 여부와 기존 예측 재현을 확인할 수 있다.</p></html>'
    (out/'report.html').write_text(page)
    status('report',state=combined['execution_status'],BC_models=sum(complete.values()),geometry_models=combined['B_models'],D_models=dcount)

if __name__=='__main__':main()
