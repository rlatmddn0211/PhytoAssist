from runtime_common import *
import numpy as np
from collections import Counter
from scipy.spatial.distance import cdist,pdist
from scipy.linalg import svd

def weights(meta):
    n=Counter(r['date'] for r in meta)
    w=np.array([1/n[r['date']] for r in meta],float)
    return w/w.sum()

def block(X,meta,c):
    ids=[i for i,r in enumerate(meta) if r['label_index']==c]
    return X[ids],[meta[i] for i in ids]

def mmd(X,Y,wx,wy,sigma):
    k=lambda a,b:np.exp(-cdist(a,b,'sqeuclidean')/(2*sigma*sigma))
    ans=float(wx@k(X,X)@wx+wy@k(Y,Y)@wy-2*wx@k(X,Y)@wy)
    assert ans>=-1e-8
    return max(ans,0.)

def geometry(S,T,sm,tm):
    sc=[];tc=[];sw=[];tw=[];parts=[]
    for c in range(3):
        x,m=block(S,sm,c);y,n=block(T,tm,c)
        if not len(x) or not len(y):return {'available':False,'reason':'at least one class absent','source_n':len(sm),'target_n':len(tm)}
        wx=weights(m);wy=weights(n);a=wx@x;b=wy@y
        sc.append(a);tc.append(b);sw.append(float(wx@np.sum((x-a)**2,axis=1)));tw.append(float(wy@np.sum((y-b)**2,axis=1)))
        parts.append((x,y,wx,wy,m,n))
    sc=np.stack(sc);tc=np.stack(tc);delta_c=tc-sc;delta=delta_c.mean(0)
    denominator=float(np.sum(delta_c**2));residual=float(np.sum((delta_c-delta)**2)/denominator) if denominator>0 else None
    pairrows=[]
    for c,d in [(0,1),(0,2),(1,2)]:
        a=sc[d]-sc[c];b=tc[d]-tc[c];na=np.linalg.norm(a);nb=np.linalg.norm(b)
        pairrows.append({'classes':[LABELS[c],LABELS[d]],'source_distance':float(na),'target_distance':float(nb),
                        'direction_cosine':float(a@b/(na*nb)) if na*nb else None,'distance_ratio':float(nb/na) if na else None})
    ds=pdist(S);positive=ds[ds>0];sigma=float(np.median(positive)) if len(positive) else 1.
    class_stats=[]
    for c,(x,y,wx,wy,m,n) in enumerate(parts):
        class_stats.append({'label':LABELS[c],'source_n':len(x),'target_n':len(y),'source_dates':len(set(r['date'] for r in m)),'target_dates':len(set(r['date'] for r in n)),
            'source_within_rms':float(np.sqrt(sw[c])),'target_within_rms':float(np.sqrt(tw[c])),
            'centroid_shift_norm':float(np.linalg.norm(delta_c[c])),
            'mmd2':mmd(x,y,wx,wy,sigma),'mmd2_after_descriptive_translation':mmd(x,y-delta,wx,wy,sigma)})
    sep_s=float(np.mean([p['source_distance'] for p in pairrows]));sep_t=float(np.mean([p['target_distance'] for p in pairrows]))
    simple_sc=np.stack([block(S,sm,c)[0].mean(0) for c in range(3)]);simple_tc=np.stack([block(T,tm,c)[0].mean(0) for c in range(3)])
    dd=simple_tc-simple_sc;den=float((dd**2).sum())
    wx=np.array([weights([r for r in sm if r['label_index']==c])[j]/3 for c in range(3) for j in range(sum(r['label_index']==c for r in sm))])
    wy=np.array([weights([r for r in tm if r['label_index']==c])[j]/3 for c in range(3) for j in range(sum(r['label_index']==c for r in tm))])
    xx=np.concatenate([p[0] for p in parts]);yy=np.concatenate([p[1] for p in parts])
    result={'available':True,'class_stats':class_stats,'class_pairs':pairrows,'shared_translation_residual_ratio':residual,
            'mean_pair_direction_cosine':float(np.mean([p['direction_cosine'] for p in pairrows])),
            'shared_translation_norm':float(np.linalg.norm(delta)),
            'translation_norm_over_source_between_class_distance':float(np.linalg.norm(delta)/sep_s) if sep_s else None,
            'source_mean_between_class_distance':sep_s,'target_mean_between_class_distance':sep_t,
            'source_separation_over_within_rms':float(sep_s/np.sqrt(np.mean(sw))) if np.mean(sw)>0 else None,
            'target_separation_over_within_rms':float(sep_t/np.sqrt(np.mean(tw))) if np.mean(tw)>0 else None,
            'mmd_bandwidth_source_median_distance':sigma,'balanced_global_mmd2':mmd(xx,yy,wx,wy,sigma),
            'balanced_global_mmd2_after_descriptive_translation':mmd(xx,yy-delta,wx,wy,sigma),
            'photo_weighted_residual_ratio':float(((dd-dd.mean(0))**2).sum()/den) if den else None,
            'minimum_class_source_n':min(x['source_n'] for x in class_stats),'minimum_class_target_n':min(x['target_n'] for x in class_stats)}
    return result,delta

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--refresh',action='store_true');args=ap.parse_args()
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'B_geometry';out.mkdir(exist_ok=True)
    results=[]
    for directory in sorted((ROOT/'BC_models/holdout').glob('*')):
        if not (directory/'completed.json').exists():continue
        name=directory.name;dest=out/(name+'.json')
        if dest.exists() and not args.refresh:results.append(json.loads(dest.read_text()));continue
        guard();z=np.load(directory/'source_features.npz');X=z['features'].astype(float);p=z['probabilities'];meta=rows(directory/'source_metadata.jsonl')
        assert list(z['source_ids'])==[r['source_id'] for r in meta]
        source,target=name[3:].split('_to_')
        si=[i for i,r in enumerate(meta) if r['place']==source and r['development_role']=='validation']
        ti=[i for i,r in enumerate(meta) if r['place']==target]
        di=[i for i,r in enumerate(meta) if r['place']==source]
        sm=[meta[i] for i in si];tm=[meta[i] for i in ti];S=X[si];T=X[ti]
        primary,delta=geometry(S,T,sm,tm)
        all_dev,_=geometry(X[di],T,[meta[i] for i in di],tm)
        cs=[];ct=[]
        for c in range(3):
            common={(r['date'],r['view']) for r in sm if r['label_index']==c}&{(r['date'],r['view']) for r in tm if r['label_index']==c}
            cs += [j for j,r in enumerate(sm) if r['label_index']==c and (r['date'],r['view']) in common]
            ct += [j for j,r in enumerate(tm) if r['label_index']==c and (r['date'],r['view']) in common]
        matched=geometry(S[cs],T[ct],[sm[i] for i in cs],[tm[i] for i in ct])
        if isinstance(matched,tuple):matched=matched[0]
        # Weighted PCA fitted to source validation only, class/date balanced.
        w=np.zeros(len(sm))
        for c in range(3):
            ids=[i for i,r in enumerate(sm) if r['label_index']==c];w[ids]=weights([sm[i] for i in ids])/3
        mean=w@S;_,sv,vh=svd((S-mean)*np.sqrt(w[:,None]),full_matrices=False,check_finite=False)
        pcs=vh[:2].T;var=(sv[:2]**2/np.sum(sv**2)).tolist();ps=(S-mean)@pcs;pt=(T-mean)@pcs;ptshift=(T-delta-mean)@pcs
        result={'model_id':name,'species_code':name[:2],'plant_name':meta[0]['plant_name'],'source_environment':source,'target_environment':target,
                'source_reference':'validation used for model selection','primary_date_balanced':primary,'all_source_development_supplement':all_dev,
                'matched_date_view_supplement':matched,'source_pca_explained_variance_ratio':var,
                'source_reference_accuracy':float((p[si].argmax(1)==np.array([r['label_index'] for r in sm])).mean()),
                'target_accuracy':float((p[ti].argmax(1)==np.array([r['label_index'] for r in tm])).mean()),
                'feature_cache_sha256':sha(directory/'source_features.npz')}
        save(dest,result);results.append(result)
        fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
        for ax,coordinates,title in [(axes[0],pt,'Observed coordinates'),(axes[1],ptshift,'Target translated for description only')]:
            for c,color in enumerate(['#2c7fb8','#d95f0e','#31a354']):
                sidx=np.array([r['label_index']==c for r in sm]);tidx=np.array([r['label_index']==c for r in tm])
                source_edge=np.where(p[si].argmax(1)[sidx]==c,'#333333','#ef2222')
                target_edge=np.where(p[ti].argmax(1)[tidx]==c,'#333333','#ef2222')
                ax.scatter(ps[sidx,0],ps[sidx,1],c=color,s=15,alpha=.5,marker='o',edgecolors=source_edge,linewidths=.4,label=LABELS[c]+' / source')
                ax.scatter(coordinates[tidx,0],coordinates[tidx,1],c=color,s=17,alpha=.5,marker='^',edgecolors=target_edge,linewidths=.4,label=LABELS[c]+' / target')
            ax.set_title(title);ax.set_xlabel(f'PC1 ({var[0]*100:.1f}% source variance)');ax.set_ylabel(f'PC2 ({var[1]*100:.1f}%)');ax.grid(alpha=.15)
        axes[0].legend(fontsize=7,loc='best')
        limits=np.concatenate([ps,pt,ptshift]);xmin,ymin=limits.min(0);xmax,ymax=limits.max(0)
        for ax in axes:ax.set_xlim(xmin-.03*(xmax-xmin),xmax+.03*(xmax-xmin));ax.set_ylim(ymin-.03*(ymax-ymin),ymax+.03*(ymax-ymin))
        fig.suptitle(f'{name} {NAMES[int(name[:2])-1]} | treatment labels | red outline: label mismatch\nShared-shift residual={primary["shared_translation_residual_ratio"]:.3f}; mean class-pair cosine={primary["mean_pair_direction_cosine"]:.3f}',fontsize=10)
        fig.savefig(out/(name+'_pca.png'),dpi=135);plt.close(fig)
        status('B',state='geometry_complete',model=name,residual=primary['shared_translation_residual_ratio'],pair_cosine=primary['mean_pair_direction_cosine'])
    if results:
        fields=['shared_translation_residual_ratio','mean_pair_direction_cosine','source_separation_over_within_rms','target_separation_over_within_rms','balanced_global_mmd2','balanced_global_mmd2_after_descriptive_translation']
        summary={'status':'complete' if len(results)==30 else 'partial','models':len(results),'results':results,
                 'descriptive_means':{f:float(np.mean([r['primary_date_balanced'][f] for r in results])) for f in fields},
                 'descriptive_medians':{f:float(np.median([r['primary_date_balanced'][f] for r in results])) for f in fields},
                 'no_target_labels_used_to_change_predictions':True,'inference':'within acquired setups, not independent pot effects'}
        save(out/'summary.json',summary);status('B',state=summary['status'],models=len(results),means=summary['descriptive_means'])

if __name__=='__main__':main()
