"""Freeze the six-class LOEO sample, then extract original-method leaf inputs.

External archives are read-only. No model fitting or inference occurs here.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from io import BytesIO
import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / 'Reviewer1_Comments1_3_DataAudit_20261112'
CODES = ['03','08','10','13','14','15']
LABELS = ['normal','overwatered','underwatered']
MAP = {'1':'underwatered','2':'normal','3':'overwatered'}
STATE_MAP = {'건조':'underwatered','일반':'normal','과습':'overwatered'}
BINS = [(360,660,540),(660,900,780),(900,1260,1020)]

def stamp(): return datetime.now(timezone.utc).isoformat()
def sha(b): return hashlib.sha256(b).hexdigest()
def write_json(path,d):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)
def write_jsonl(path,rows):
    with path.open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')

def freeze():
    db=sqlite3.connect(f'file:{AUDIT / "dataset_inventory.sqlite"}?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    q='SELECT * FROM canonical_labels WHERE species IN ('+','.join('?'*len(CODES))+') ORDER BY stem'
    best={}; flow=Counter(); group_dates=defaultdict(set)
    for r in db.execute(q,CODES):
        flow['available_sources']+=1
        if r['class_id']!=r['pot_group'] or r['capture_time'][2:8]!=r['day']:
            flow['conflicting_metadata']+=1;continue
        if STATE_MAP.get(r['environment'])!=MAP[r['treatment']]:
            raise RuntimeError('Conflicting treatment label '+r['stem'])
        dt=datetime.strptime(r['capture_time'],'%Y%m%d%H%M')
        minute=60*dt.hour+dt.minute
        chosen_bin=next((i for i,(lo,hi,_) in enumerate(BINS) if lo<=minute<hi),None)
        if chosen_bin is None:
            flow['outside_time_bins']+=1;continue
        key=(r['pot_group'],r['day'],r['view'],chosen_bin)
        priority=(abs(minute-BINS[chosen_bin][2]),r['stem'])
        if key not in best or priority<best[key][0]:best[key]=(priority,dict(r))
    selected=[]
    for key,(_,r) in sorted(best.items()):
        image=db.execute('''SELECT a.path,m.member,m.bytes,m.crc FROM members m
            JOIN archives a USING(archive_id) WHERE m.stem=? AND m.extension='.jpg'
            ORDER BY CASE WHEN a.kind='TS' AND a.primary_copy=1 THEN 0
                          WHEN a.kind='TS' THEN 1 WHEN a.kind='VS' THEN 2
                          WHEN a.kind='SbL' THEN 3 ELSE 4 END,a.archive_id LIMIT 1''',(r['stem'],)).fetchone()
        if image is None:raise RuntimeError('Missing image '+r['stem'])
        label_archive=db.execute('SELECT path FROM archives WHERE archive_id=?',(r['archive_id'],)).fetchone()[0]
        date=datetime.strptime(r['day'],'%y%m%d').date().isoformat()
        group_dates[r['pot_group']].add(date)
        selected.append({
            'source_id':r['stem'],'species_code':r['species'],'plant_name':r['plant_name'],
            'group':r['pot_group'],'place':r['pot_group'].split('-')[-2],
            'treatment_code':r['treatment'],'label':MAP[r['treatment']],
            'label_index':LABELS.index(MAP[r['treatment']]),'view':r['view'],
            'date':date,'capture_time':r['capture_time'],'time_bin':key[-1],
            'image_archive':image['path'],'image_member':image['member'],
            'source_bytes':image['bytes'],'source_zip_crc':image['crc'],
            'label_archive':label_archive,'label_member':r['member'],'label_source':r['kind']
        })
    cutoffs={}
    for group,dates in group_dates.items():
        dates=sorted(dates);nval=max(1,math.ceil(len(dates)*.2))
        val_start=dates[-nval]
        train_before=(datetime.fromisoformat(val_start)-timedelta(days=2)).date().isoformat()
        cutoffs[group]={'validation_start':val_start,'training_dates_before':train_before,
                        'observed_dates':len(dates),'validation_observed_dates':nval,'gap_calendar_days':2}
    for r in selected:
        cut=cutoffs[r['group']]
        role='validation' if r['date']>=cut['validation_start'] else ('train' if r['date']<cut['training_dates_before'] else 'gap')
        r['development_role']=role
    selected.sort(key=lambda r:r['source_id'])
    manifest=ROOT/'manifests/selected_sources.jsonl'
    write_jsonl(manifest,selected)
    counts=defaultdict(Counter)
    for r in selected:counts[r['group']][r['development_role']]+=1
    protocol={
      'frozen_at_utc':stamp(),'status':'Frozen before training and test inference',
      'cohort_species_codes':CODES,'class_order':LABELS,'seed':42,
      'reference_label':'Irrigation-treatment Environment inherited by selected-leaf crops; not instantaneous VWC or independent leaf-state ground truth.',
      'available_source_images':flow['available_sources'],'selected_source_images':len(selected),
      'base_setup_groups':len(group_dates),'flow':dict(flow),
      'group_rule':'Species/place/treatment setup. All dates, H/V views, leaf crops, augmentations and possible replacement episodes remain together in the outer fold.',
      'sampling':{'bins_minutes':BINS,'selection':'Closest capture to bin target; source-ID tie break; at most 3 images per view per group-date. No performance-based selection.'},
      'development_selection':{'validation_fraction_of_observed_dates':.2,'rounding':'ceil','position':'last dates within each training-side group','gap_calendar_days':2,'interpretation':'Same-pot chronological model-selection set, not an independent-pot validation set.'},
      'group_date_cutoffs':cutoffs,'group_source_counts':{k:dict(v) for k,v in sorted(counts.items())},
      'outer_folds':[{'name':'L_to_B','train_place':'L','test_place':'B'},{'name':'B_to_L','train_place':'B','test_place':'L'}],
      'all_test_dates_used':True,
      'source_manifest_sha256':sha(manifest.read_bytes()),
      'input_preparation':'cv2 decode original JPEG; supplied polygon bounding box with original integer clipping; cv2 JPEG encode at quality 95 as in original crop-writing code; PIL RGB decode and nearest-neighbor resize to 224x224 as original flow_from_directory default; lossless PNG cache. No padding, masking, or test augmentation in the primary run.',
      'architecture':'MobileNetV3Large ImageNet include_top=False include_preprocessing=True; GlobalAveragePooling2D; Dropout(0.4); Dense(3,softmax).',
      'training':{'batch_size':32,'head_epochs_max':15,'head_lr':.001,'fine_tune_epochs_max':15,'fine_tune_lr':.00001,'fine_tune_last_backbone_layers':60,'early_stopping':{'monitor':'val_loss','patience':5,'restore_best_weights':True},'reduce_lr':{'monitor':'val_loss','factor':.5,'patience':3},'class_weights':'n_train_crops/(3*class_train_crop_count)','augmentation':{'rotation_range':15,'width_shift_range':.1,'height_shift_range':.1,'zoom_range':.2,'horizontal_flip':True,'interpolation_order':1,'fill_mode':'nearest'},'final_model_selection':'Use restored best validation-loss fine-tuning weights, as in the recovered two-stage training workflow. No test-based stage selection.'},
      'run_order':'03,08,10,13,14,15; L_to_B then B_to_L for each. All model fits complete before final held-out inference.',
      'primary_reports':'Per-fold/per-species leaf-crop and source-image mean-probability aggregation accuracy, balanced accuracy, macro-F1, class metrics, confusion matrices, group counts; equal-group and equal-species summaries.',
      'failures':'Do not replace a selected photograph after decode/annotation failure; log all exclusions and images with zero valid leaf crops. Report total-selected and scored-source denominators.',
      'optional_controls':'Matched image-random and masking analyses are separate extensions; the primary run is 12 refitted moisture classifiers only.',
      'scope':'Six classes selected by coverage before model evaluation. No full pipeline or physiological advice validation; no extrapolation to all 15 classes.',
      'prepare_script_sha256':sha(Path(__file__).read_bytes())
    }
    write_json(ROOT/'protocol.json',protocol)
    shutil.copy2(AUDIT/'source_code_evidence/phyto_moisture_training_original.ipynb',ROOT/'evidence/original_training.ipynb')
    shutil.copy2(AUDIT/'source_code_evidence/phyto_moisture_split_original.ipynb',ROOT/'evidence/original_split_and_crop.ipynb')
    db.close()
    print(json.dumps({'frozen':True,'selected_sources':len(selected),'groups':len(group_dates),'per_species':dict(Counter(r['species_code'] for r in selected)),'manifest_sha256':protocol['source_manifest_sha256']},ensure_ascii=False),flush=True)
    return selected

def extract(selected):
    import cv2
    import numpy as np
    from PIL import Image
    cv2.setNumThreads(1)
    zips={}
    def getzip(path):
        if path not in zips:zips[path]=zipfile.ZipFile(path)
        return zips[path]
    # Read each image archive in physical offset order to reduce external-disk seeks.
    ordered=sorted(selected,key=lambda r:(r['image_archive'],getzip(r['image_archive']).getinfo(r['image_member']).header_offset))
    crop_rows=[]; source_rows=[];errors=[]
    started=time.monotonic()
    progress=ROOT/'logs/preparation_progress.json'
    for index,r in enumerate(ordered,1):
        output=dict(r);output['crops']=[]
        try:
            payload=getzip(r['image_archive']).read(r['image_member'])
            labelbytes=getzip(r['label_archive']).read(r['label_member'])
            metadata=json.loads(labelbytes)
            img=cv2.imdecode(np.frombuffer(payload,dtype=np.uint8),cv2.IMREAD_COLOR)
            if img is None:raise ValueError('image_decode_failed')
            h,w=img.shape[:2]
            output.update({'image_sha256':sha(payload),'label_sha256':sha(labelbytes),'width':w,'height':h})
            for j,ann in enumerate(metadata.get('annotations',[])):
                try:
                    poly=ann.get('plant_polygon',[])
                    if len(poly)<6 or len(poly)%2:raise ValueError('invalid_polygon_length')
                    if not all(math.isfinite(float(v)) for v in poly):raise ValueError('nonfinite_polygon')
                    x1=max(0,int(min(poly[0::2])));x2=min(w,int(max(poly[0::2])))
                    y1=max(0,int(min(poly[1::2])));y2=min(h,int(max(poly[1::2])))
                    crop=img[y1:y2,x1:x2]
                    if crop.size==0:raise ValueError('empty_clipped_box')
                    ok,jpg=cv2.imencode('.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,95])
                    if not ok:raise ValueError('crop_jpeg_encode_failed')
                    prepared=Image.open(BytesIO(jpg.tobytes())).convert('RGB').resize((224,224),resample=Image.Resampling.NEAREST)
                    cropid=f'{r["source_id"]}_leaf{j:02d}'
                    path=ROOT/'data'/r['species_code']/(cropid+'.png')
                    path.parent.mkdir(exist_ok=True)
                    prepared.save(path,format='PNG',compress_level=3)
                    row={**r,'crop_id':cropid,'crop_path':str(path.resolve()),'annotation_index':j,'annotation_title':ann.get('plant_polygonTitle'),'box_xyxy':[x1,y1,x2,y2],'crop_png_sha256':sha(path.read_bytes()),'input_pixels_sha256':sha(np.asarray(prepared).tobytes())}
                    crop_rows.append(row);output['crops'].append(cropid)
                except Exception as exc:
                    errors.append({'source_id':r['source_id'],'annotation_index':j,'error':repr(exc)})
            output['valid_crop_count']=len(output['crops'])
            if not output['crops']:errors.append({'source_id':r['source_id'],'error':'no_valid_leaf_crop'})
        except Exception as exc:
            output['valid_crop_count']=0;output['error']=repr(exc)
            errors.append({'source_id':r['source_id'],'error':repr(exc)})
        source_rows.append(output)
        if index%100==0 or index==len(ordered):
            elapsed=time.monotonic()-started
            p={'updated_at_utc':stamp(),'sources_done':index,'sources_total':len(ordered),'crops':len(crop_rows),'errors':len(errors),'elapsed_seconds':elapsed,'estimated_remaining_seconds':elapsed/index*(len(ordered)-index),'current_species':r['species_code'],'disk_free_bytes':shutil.disk_usage(ROOT).free}
            write_json(progress,p)
            if index%500==0 or index==len(ordered):print(json.dumps(p),flush=True)
            if p['disk_free_bytes']<2_000_000_000:raise RuntimeError('Less than 2GB free; stop preparation before exhausting disk.')
    for z in zips.values():z.close()
    crop_rows.sort(key=lambda r:r['crop_id']);source_rows.sort(key=lambda r:r['source_id'])
    write_jsonl(ROOT/'manifests/crops.jsonl',crop_rows)
    write_jsonl(ROOT/'manifests/prepared_sources.jsonl',source_rows)
    write_json(ROOT/'manifests/preparation_errors.json',errors)
    folds=[]
    for code in CODES:
        for name,place,test in [('L_to_B','L','B'),('B_to_L','B','L')]:
            subsets={
              'train':[r for r in crop_rows if r['species_code']==code and r['place']==place and r['development_role']=='train'],
              'validation':[r for r in crop_rows if r['species_code']==code and r['place']==place and r['development_role']=='validation'],
              'test':[r for r in crop_rows if r['species_code']==code and r['place']==test]
            }
            assert not {r['group'] for r in subsets['train']} & {r['group'] for r in subsets['test']}
            assert not {r['source_id'] for r in subsets['train']} & {r['source_id'] for r in subsets['validation']}
            for part in ['train','validation','test']:
                assert set(r['label'] for r in subsets[part])==set(LABELS),(code,name,part)
            folds.append({'species_code':code,'fold':name,'subsets':{part:{'crops':len(v),'sources':len(set(r['source_id'] for r in v)),'groups':sorted(set(r['group'] for r in v)),'label_counts':dict(Counter(r['label'] for r in v))} for part,v in subsets.items()}})
    summary={'completed_at_utc':stamp(),'selected_sources':len(selected),'prepared_sources':len(source_rows),'sources_with_valid_crops':sum(bool(r['crops']) for r in source_rows),'leaf_crops':len(crop_rows),'errors':len(errors),'folds':folds,'crop_manifest_sha256':sha((ROOT/'manifests/crops.jsonl').read_bytes()),'prepared_source_manifest_sha256':sha((ROOT/'manifests/prepared_sources.jsonl').read_bytes()),'elapsed_seconds':time.monotonic()-started}
    write_json(ROOT/'manifests/preparation_summary.json',summary)
    print('PREPARATION_COMPLETE',json.dumps({k:v for k,v in summary.items() if k!='folds'}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--extract',action='store_true');args=ap.parse_args()
    manifest=ROOT/'manifests/selected_sources.jsonl'
    if manifest.exists():
        selected=[json.loads(line) for line in manifest.read_text().splitlines()]
        protocol=json.loads((ROOT/'protocol.json').read_text())
        assert sha(manifest.read_bytes())==protocol['source_manifest_sha256']
        print('USING_FROZEN_MANIFEST',len(selected),flush=True)
    else:selected=freeze()
    if args.extract:extract(selected)
