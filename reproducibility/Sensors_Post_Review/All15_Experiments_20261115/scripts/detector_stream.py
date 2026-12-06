"""ZIP-backed test dataloader and auditable Ultralytics metric replay."""
from shared import *
import sys, gzip, zlib, math
import numpy as np
import cv2
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import DetMetrics

CAT=POST/'All15_Data_Preparation_20261115/dataset'
sys.path.insert(0,str(CAT.parent))
from archive_dataset import ArchiveDataset

def read_record(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def save_record(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    with gzip.open(tmp,'wt') as f:json.dump(row,f,separators=(',',':'),allow_nan=False)
    tmp.replace(path)

def prepare_batch(row,raw,size):
    assert len(raw)==row['image_bytes'] and zlib.crc32(raw)==row['image_zip_crc']
    bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:raise ValueError('JPEG decode failed: '+row['source_id'])
    h,w=bgr.shape[:2]
    # Preserve the original preprocessing recipe's six-decimal YOLO labels.
    norm=[]
    for x1,y1,x2,y2 in row['ground_truth_polygon_boxes']:
        a=[round((x1+x2)/2/w,6),round((y1+y2)/2/h,6),round((x2-x1)/w,6),round((y2-y1)/h,6)]
        if min(a)<0 or max(a)>1 or a[2]<=0 or a[3]<=0:raise ValueError('Invalid normalized annotation '+row['source_id'])
        norm.append(a)
    norm=np.asarray(norm,np.float32).reshape(-1,4)
    boxes=np.empty_like(norm)
    boxes[:,0]=(norm[:,0]-norm[:,2]/2)*w;boxes[:,2]=(norm[:,0]+norm[:,2]/2)*w
    boxes[:,1]=(norm[:,1]-norm[:,3]/2)*h;boxes[:,3]=(norm[:,1]+norm[:,3]/2)*h
    ratio=min(size/h,size/w);left=round((size-round(w*ratio))/2-.1);top=round((size-round(h*ratio))/2-.1)
    transformed=boxes.copy();transformed[:,[0,2]]=transformed[:,[0,2]]*ratio+left;transformed[:,[1,3]]=transformed[:,[1,3]]*ratio+top
    xywh=np.empty_like(transformed)
    xywh[:,:2]=(transformed[:,:2]+transformed[:,2:])/2/size;xywh[:,2:]=(transformed[:,2:]-transformed[:,:2])/size
    img=LetterBox(new_shape=(size,size),auto=False,scale_fill=False,scaleup=True,center=True)(image=bgr)
    assert img.shape[:2]==(size,size)
    n=len(norm)
    return {'img':torch.from_numpy(np.ascontiguousarray(img.transpose(2,0,1)[::-1])).unsqueeze(0),
        'batch_idx':torch.zeros(n),'cls':torch.zeros((n,1)),'bboxes':torch.from_numpy(xywh),
        'ori_shape':[(h,w)],'resized_shape':[(size,size)],'ratio_pad':[((ratio,ratio),(left,top))],
        'im_file':[row['source_id']+'.jpg'],'source_record':row,
        'source_image_sha256':hashlib.sha256(raw).hexdigest(),'gt_original_xyxy':boxes.tolist()}

class StreamLoader:
    def __init__(self,rows,size):self.rows=rows;self.size=size;self.dataset=self
    def __len__(self):return len(self.rows)
    def __iter__(self):
        with ArchiveDataset(CAT) as ds:
            for row in self.rows:
                check_pause('04_leaf_detector_test',next_source_id=row['source_id'])
                raw=ds._archive(row['image_archive_id']).read(row['image_member'])
                yield prepare_batch(row,raw,self.size)

def validator_type(rows,size,folder,model_sha,manifest_sha,report_progress=True):
    class SavedDetectionValidator(DetectionValidator):
        def get_dataloader(self,dataset_path,batch_size):return StreamLoader(rows,size)
        def update_metrics(self,preds,batch):
            r=batch['source_record'];p=preds[0];g=self._prepare_batch(0,batch)
            scorable=len(g['cls'])>0
            if scorable:
                super().update_metrics(preds,batch)
                tp=self.metrics.stats['tp'][-1]
            else:
                # Empty/invalid designated-leaf annotations do not establish true negative images.
                self.seen+=1;tp=self._process_batch(p,g)['tp']
            rec={'source_id':r['source_id'],'species_code':r['species_code'],'setup_group':r['setup_group'],
                 'capture_time':r['capture_time'],'independence':r['original_detector_independence'],
                 'model_sha256':model_sha,'manifest_sha256':manifest_sha,'label_sha256':r['label_sha256'],
                 'source_image_sha256':batch['source_image_sha256'],'original_shape':list(batch['ori_shape'][0]),
                 'input_shape':list(batch['img'].shape[2:]),'gt_original_xyxy':batch['gt_original_xyxy'],
                 'ground_truth_xyxy_input':g['bboxes'].cpu().tolist(),
                 'predictions_xyxy_conf_cls':torch.cat([p['bboxes'],p['conf'][:,None],p['cls'][:,None]],dim=1).cpu().tolist(),
                 'ultralytics_tp_at_iou_50_to_95':tp.tolist(),'box_metrics_scorable':scorable,
                 'completed_utc':stamp()}
            save_record(folder/'records'/(r['source_id']+'.json.gz'),rec)
            if report_progress and (self.seen%25==0 or self.seen==len(rows)):
                progress('04_leaf_detector_test','evaluating',current_species=r['species_code'],
                         new_images_completed=self.seen,new_images_total=len(rows))
                print('DETECTOR_IMAGES',r['species_code'],self.seen,len(rows),flush=True)
    return SavedDetectionValidator

def replay_metrics(records,folder,validate_saved_tp=True):
    validator=DetectionValidator(save_dir=folder/'metric_replay',args={'task':'detect','plots':False,'verbose':False})
    full=DetMetrics(names={0:'leaf'});restricted=DetMetrics(names={0:'leaf'})
    usable=[r for r in records if len(r['ground_truth_xyxy_input'])>0]
    fixed={'true_positive':0,'false_positive':0,'false_negative':0,'images_without_detection':0,'images':len(usable),'ground_truth_boxes':0,'predictions':0}
    no_low=0;cap=0
    for r in usable:
        gt=torch.tensor(r['ground_truth_xyxy_input'],dtype=torch.float32).reshape(-1,4)
        arr=torch.tensor(r['predictions_xyxy_conf_cls'],dtype=torch.float32).reshape(-1,6)
        g={'bboxes':gt,'cls':torch.zeros(len(gt))}
        p={'bboxes':arr[:,:4],'conf':arr[:,4],'cls':arr[:,5]}
        tp=validator._process_batch(p,g)['tp']
        if validate_saved_tp:np.testing.assert_array_equal(tp,np.asarray(r['ultralytics_tp_at_iou_50_to_95'],dtype=bool).reshape(-1,10))
        stat={'tp':tp,'conf':p['conf'].numpy(),'pred_cls':p['cls'].numpy(),'target_cls':g['cls'].numpy(),'target_img':np.unique(g['cls'].numpy())}
        full.update_stats(stat)
        mask=arr[:,4]>=.25;cut={k:v[mask] for k,v in p.items()};tp_cut=validator._process_batch(cut,g)['tp']
        restricted.update_stats({**stat,'tp':tp_cut,'conf':cut['conf'].numpy(),'pred_cls':cut['cls'].numpy()})
        matched=int(tp_cut[:,0].sum());preds=int(mask.sum());truth=len(gt)
        fixed['true_positive']+=matched;fixed['false_positive']+=preds-matched;fixed['false_negative']+=truth-matched
        fixed['images_without_detection']+=int(preds==0);fixed['ground_truth_boxes']+=truth;fixed['predictions']+=preds
        no_low+=int(len(arr)==0);cap+=int(len(arr)==300)
    full.process(plot=False);restricted.process(plot=False)
    t=fixed['true_positive'];p=t/max(1,t+fixed['false_positive']);r=t/max(1,t+fixed['false_negative'])
    fixed.update(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0,confidence_threshold=.25,matching_iou=.5)
    return {'images':len(records),'images_with_usable_ground_truth':len(usable),'unscorable_source_ids':[r.get('source_id') for r in records if not r['ground_truth_xyxy_input']],
            'annotated_boxes':fixed['ground_truth_boxes'],
            'AP_confidence_floor_0_001':{k:float(v) for k,v in full.results_dict.items()},
            'AP_restricted_to_confidence_0_25':{k:float(v) for k,v in restricted.results_dict.items()},
            'fixed_confidence_0_25':fixed,'images_without_any_prediction_at_0_001':no_low,
            'images_reaching_max_det_300':cap,
            'metric_note':'AP is area under the PR curve; Ultralytics Box(P)/Box(R) use its curve-derived F1 point and are not the fixed 0.25 operating-point results. No curve-derived operating point is adopted for deployment.'}
