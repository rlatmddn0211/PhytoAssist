"""Provider polygon masks; outside-annotation is NOT asserted to be background."""
from runtime_common import *
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from collections import Counter,defaultdict

def main():
    verify_design();out=ROOT/'D_annotation_occlusion';out.mkdir(exist_ok=True)
    (out/'masks').mkdir(exist_ok=True);(out/'review').mkdir(exist_ok=True)
    sources={r['source_id']:r for r in rows(DATA/'manifests/prepared_sources.jsonl')}
    crops={r['crop_id']:r for r in rows(DATA/'manifests/crops.jsonl')}
    selected=rows(ROOT/'mask_sample_manifest.jsonl');records=[];tiles=[]
    save(out/'scope_before_execution.json',{
        'status':'documented_scope_amendment_before_occlusion_results',
        'reason':'Available annotations cover selected leaf polygons, not exhaustive pixel labels for every leaf, stem and background.',
        'primary_region':'annotated target-leaf polygon/envelope',
        'complement':'outside annotated target-leaf region; may contain other plant tissue',
        'full_background_vs_plant_experiment':'requires additional semantic masks; not replaced or claimed completed by this supplement',
        'mask_origin':'AI Hub provider annotations; geometry transferred to unchanged crops',
        'new_human_boundary_verification':False,
        'neutral_fill':'RGB mean of source-environment validation crops, same perturbation for compared models',
        'blur_fill':'Gaussian blur sigma=12 px, kernel=73 px on the 224px input',
        'equal_area_budget':'min(10% input pixels, 50% annotated pixels, 50% complement pixels); unavailable if <1% input',
        'patch_selection':'nearest eligible pixels to a fixed hash-selected region pixel; matched random-location control',
        'no_samples_selected_from_model_outputs':True})
    for sample in selected:
        s=sources[sample['source_id']];lab_path=Path(s['local_label_path']);assert sha(lab_path)==s['label_sha256']
        lab=json.loads(lab_path.read_text())
        for cid in sample['crop_ids']:
            c=crops[cid];poly=lab['annotations'][c['annotation_index']]['plant_polygon'];box=c['box_xyxy'];x0,y0,x1,y1=box
            points=[(float(poly[i])-x0,float(poly[i+1])-y0) for i in range(0,len(poly),2)]
            mask=Image.new('L',(x1-x0,y1-y0),0);ImageDraw.Draw(mask).polygon(points,fill=255)
            mask=mask.resize((224,224),Image.Resampling.NEAREST);path=out/'masks'/(cid+'.png');mask.save(path)
            arr=np.asarray(mask)>0;area=int(arr.sum());n=224*224
            budget=min(int(.1*n),area//2,(n-area)//2)
            records.append({**sample,'crop_id':cid,'crop_path':c['crop_path'],'mask_path':str(path.resolve()),'mask_sha256':sha(path),
                'annotation_index':c['annotation_index'],'annotation_title':c['annotation_title'],'label_json_sha256':s['label_sha256'],
                'annotated_area_fraction':area/n,'equal_area_pixels':budget if budget>=int(.01*n) else None,
                'human_review_status':'unreviewed','outside_region_semantics':'unverified; may contain unannotated plant tissue'})
            image=Image.open(c['crop_path']).convert('RGB');overlay=np.array(image,dtype=float);overlay[arr]=.6*overlay[arr]+.4*np.array([255,40,140]);overlay=Image.fromarray(overlay.astype('uint8'))
            tile=Image.new('RGB',(284,178),'white');tile.paste(image.resize((140,140)),(0,18));tile.paste(overlay.resize((140,140)),(142,18))
            draw=ImageDraw.Draw(tile);draw.text((3,1),f'{len(records):03d} {c["species_code"]} {c["place"]} {c["label"]}',fill='black');draw.text((3,160),f'{c["date"]}  leaf{c["annotation_index"]}  area {area/n:.2f}',fill='black');tiles.append(tile)
    save_rows(out/'mask_manifest.jsonl',records)
    for first in range(0,len(tiles),24):
        sheet=Image.new('RGB',(284*4,178*6),'#eeeeee')
        for j,tile in enumerate(tiles[first:first+24]):sheet.paste(tile,((j%4)*284,(j//4)*178))
        sheet.save(out/'review'/f'masks_{first//24+1:02d}.jpg',quality=90)
    # Mean colours use source validation only, never target treatment labels.
    sums=defaultdict(lambda:np.zeros(3));counts=Counter()
    for c in crops.values():
        if c['development_role']!='validation':continue
        key=c['species_code']+'_'+c['place'];a=np.asarray(Image.open(c['crop_path']).convert('RGB'),np.float64)
        sums[key]+=a.mean(axis=(0,1));counts[key]+=1
    means={k:{'rgb':(v/counts[k]).tolist(),'validation_crops':counts[k]} for k,v in sums.items()}
    save(out/'source_validation_rgb.json',means)
    save(out/'preparation.json',{'source_photos':len(selected),'crops':len(records),'review_sheets':15,
        'equal_area_unavailable_crops':sum(r['equal_area_pixels'] is None for r in records),
        'area_fraction_range':[min(r['annotated_area_fraction'] for r in records),max(r['annotated_area_fraction'] for r in records)],
        'scope':'annotated leaf versus outside annotated leaf; not pure background masking'})
    status('D_preparation',state='complete',sources=len(selected),crops=len(records))

if __name__=='__main__':main()
