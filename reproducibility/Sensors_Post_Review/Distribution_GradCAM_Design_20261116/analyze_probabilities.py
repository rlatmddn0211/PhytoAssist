from runtime_common import *
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score
from collections import defaultdict

def metrics(rr):
    y=np.array([r['label_index'] for r in rr]);p=np.array([r['probabilities'] for r in rr]);pred=p.argmax(1)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
    assert np.isfinite(p).all() and (p>=0).all()
    alt=p.copy();alt[np.arange(len(y)),y]=-np.inf
    margin=p[np.arange(len(y)),y]-alt.max(1)
    auc=[float(roc_auc_score(y==c,p[:,c])) if len(np.unique(y==c))==2 else None for c in range(3)]
    return {'n':len(rr),'accuracy':float((y==pred).mean()),'macro_f1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
       'class_counts':np.bincount(y,minlength=3).tolist(),'prediction_counts':np.bincount(pred,minlength=3).tolist(),
       'confusion':confusion_matrix(y,pred,labels=[0,1,2]).tolist(),'ovr_auroc':dict(zip(LABELS,auc)),
       'macro_ovr_auroc':float(np.mean(auc)) if all(a is not None for a in auc) else None,
       'mean_reference_margin':float(margin.mean()),'margin_quantiles':dict(zip(['q05','q25','q50','q75','q95'],np.quantile(margin,[.05,.25,.5,.75,.95]).tolist())),
       'mean_max_probability':float(p.max(1).mean()),'mean_entropy_nats':float((-p*np.log(np.maximum(p,1e-15))).sum(1).mean()),
       'mean_reference_probability_by_class':{LABELS[c]:float(p[y==c,c].mean()) if (y==c).any() else None for c in range(3)}}

def main():
    guard();verify_design();out=ROOT/'A_probabilities';out.mkdir(exist_ok=True)
    datasets={kind:rows(SUITE/stage/'results/all_source_predictions.jsonl') for kind,stage in [('holdout','02_environment_holdout'),('random','03_image_random_control')]}
    assert {x['source_id'] for x in datasets['holdout']}=={x['source_id'] for x in datasets['random']}
    cells=[];native=[];species=[]
    for kind,rr in datasets.items():
        for code in [f'{i:02d}' for i in range(1,16)]:
            cr=[r for r in rr if r['species_code']==code]
            species.append({'kind':kind,'species_code':code,'plant_name':cr[0]['plant_name'],**metrics(cr)})
            for place in ['L','B']:
                part=[r for r in cr if r['place']==place]
                cells.append({'kind':kind,'species_code':code,'plant_name':cr[0]['plant_name'],'place':place,'score_origin':'existing out-of-fold predictions',**metrics(part)})
            for fold in sorted(set(r['fold'] for r in cr)):
                part=[r for r in cr if r['fold']==fold]
                native.append({'kind':kind,'species_code':code,'fold':fold,**metrics(part)})
    by_id={k:{r['source_id']:r for r in rr} for k,rr in datasets.items()}
    pair=defaultdict(int)
    for sid,h in by_id['holdout'].items():
        r=by_id['random'][sid];assert (h['label_index'],h['group'])==(r['label_index'],r['group'])
        pair[f"holdout_{h['prediction_index']==h['label_index']}_random_{r['prediction_index']==r['label_index']}"]+=1
    summary={'status':'complete','not_new_independent_performance_test':True,'unit':'source photo; leaves probability-averaged in the existing evaluation',
       'unscored_selected_photos':24,'selected_photos':24729,'scored_photos':24705,
       'pooled_oof':{k:metrics(v) for k,v in datasets.items()},
       'equal_species_environment_means':{k:{metric:float(np.mean([c[metric] for c in cells if c['kind']==k])) for metric in ['accuracy','macro_f1','macro_ovr_auroc','mean_reference_margin']} for k in datasets},
       'paired_outcomes':dict(pair),'cells':cells,'native_model_folds':native,'species':species}
    save(out/'summary.json',summary)
    status('A',state='metrics_complete',equal_means=summary['equal_species_environment_means'])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    fig,axes=plt.subplots(1,3,figsize=(14,8),constrained_layout=True)
    for ax,metric,title,lo,hi in zip(axes,['accuracy','macro_ovr_auroc','mean_reference_margin'],['Accuracy','Macro one-vs-rest AUROC','Reference probability margin'],[0,0,-1],[1,1,1]):
        a=[]
        for s in range(1,16):
            vals=[]
            for k,p in [('random','L'),('random','B'),('holdout','L'),('holdout','B')]:
                vals.append(next(c[metric] for c in cells if c['kind']==k and c['species_code']==f'{s:02d}' and c['place']==p))
            a.append(vals)
        a=np.array(a)
        im=ax.imshow(a,vmin=lo,vmax=hi,cmap='RdYlBu' if lo==0 else 'RdBu');ax.set_title(title)
        ax.set_xticks(range(4),['R / L','R / B','H / L','H / B'])
        ax.set_yticks(range(15),[f'{i+1:02d} {n}' for i,n in enumerate(NAMES)] if ax==axes[0] else [])
        for y in range(15):
            for x in range(4):ax.text(x,y,f'{a[y,x]:.2f}',ha='center',va='center',fontsize=8,color='black' if .2<(a[y,x]-lo)/(hi-lo)<.8 else 'white')
        fig.colorbar(im,ax=ax,shrink=.6)
    fig.suptitle('Matched source-photo scores | R: random control; H: environment holdout\nL: living room; B: balcony | Treatment-regime labels',fontsize=12)
    fig.savefig(out/'all_species_scores.png',dpi=150);plt.close(fig)
    for code in [f'{i:02d}' for i in range(1,16)]:
        fig,axes=plt.subplots(3,2,figsize=(10,9),sharex=True,constrained_layout=True)
        for col,place in enumerate(['L','B']):
            for c,label in enumerate(LABELS):
                ax=axes[c,col]
                for kind,color in [('holdout','#cf5b27'),('random','#2877b8')]:
                    rr=[r for r in datasets[kind] if r['species_code']==code and r['place']==place]
                    for positive,style in [(True,'-'),(False,'--')]:
                        x=np.array([r['probabilities'][c] for r in rr if (r['label_index']==c)==positive])
                        count,edge=np.histogram(x,bins=np.linspace(0,1,21));ax.stairs(count/max(len(x),1),edge,color=color,linestyle=style,label=kind+(' label='+label if positive else ' other labels'))
                ax.set_title(f'{place} | score for {label}');ax.set_ylabel('Fraction per score bin');ax.grid(alpha=.15)
                if col==0 and c==0:ax.legend(fontsize=7)
                if c==2:ax.set_xlabel('Model probability')
        fig.suptitle(f'{code} {NAMES[int(code)-1]} | Existing out-of-fold predictions')
        fig.savefig(out/f'{code}_score_distributions.png',dpi=120);plt.close(fig)
    save(out/'completed.json',{'summary_sha256':sha(out/'summary.json'),'plots':16})
    status('A',state='complete',photos=24705,plots=16)

if __name__=='__main__':main()
