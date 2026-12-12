"""Common FP32 AP evaluator and lossless per-image prediction storage.
All inputs must be square 416x416, as in the frozen dataset. Native preprocessing
and post-processing are retained; all metric labels are zero-based.
"""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from benchmark_protocol import IMG_SIZE, CONF_THRESH, NMS_IOU, MAX_DETECTIONS, AP_MAX_DETECTIONS, VISUAL_THRESH, image_paths


def make_metric():
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    return MeanAveragePrecision(box_format='xyxy',iou_type='bbox',backend='pycocotools',
        iou_thresholds=[i/100 for i in range(50,96,5)],max_detection_thresholds=[1,10,AP_MAX_DETECTIONS])


def ground_truth(path,lbl_dir):
    with Image.open(path) as im:
        if im.size!=(IMG_SIZE,IMG_SIZE): raise ValueError(f'Unexpected image size: {path}: {im.size}')
    boxes=[]; labels=[]
    for line in (Path(lbl_dir)/(path.stem+'.txt')).read_text().splitlines():
        if not line.strip(): continue
        c,x,y,w,h=map(float,line.split()); labels.append(int(c))
        boxes.append([(x-w/2)*IMG_SIZE,(y-h/2)*IMG_SIZE,(x+w/2)*IMG_SIZE,(y+h/2)*IMG_SIZE])
    b=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4).clamp(0,IMG_SIZE)
    if any(c!=0 for c in labels) or ((b[:,2:]<=b[:,:2]).any()): raise ValueError(f'Invalid GT: {path}')
    return {'boxes':b,'labels':torch.tensor(labels,dtype=torch.long)}


def normalize_prediction(boxes,scores,labels):
    boxes=boxes.detach().cpu().float().reshape(-1,4); scores=scores.detach().cpu().float(); labels=labels.detach().cpu().long()
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all() or (scores<0).any() or (scores>1).any(): raise ValueError('Invalid predictions')
    boxes=boxes.clamp(0,IMG_SIZE)
    keep=(scores>=CONF_THRESH)&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    boxes,scores,labels=boxes[keep],scores[keep],labels[keep]
    if (labels!=0).any(): raise ValueError('Expected only class 0')
    order=torch.argsort(scores,descending=True,stable=True)[:MAX_DETECTIONS]
    return {'boxes':boxes[order],'scores':scores[order],'labels':labels[order]}


def configure_frcnn(model):
    model.roi_heads.nms_thresh=NMS_IOU
    model.roi_heads.score_thresh=CONF_THRESH
    model.roi_heads.detections_per_img=MAX_DETECTIONS
    return model


def build_frcnn():
    # Match training exactly, including pretrained FrozenBatchNorm architecture/eps.
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model=fasterrcnn_resnet50_fpn(weights='DEFAULT',min_size=IMG_SIZE,max_size=IMG_SIZE)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,2)
    return configure_frcnn(model)

def model_from_checkpoint(name,path,device):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    if name=='faster_rcnn':
        model=build_frcnn()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return configure_frcnn(model).float().to(device).eval()
    from ultralytics import YOLO,RTDETR
    return (RTDETR if name=='rt_detr' else YOLO)(str(path))


def matched(pred,target):
    """Score-ordered, one-to-one IoU50 matching for descriptive P/R."""
    from torchvision.ops import box_iou
    keep=pred['scores']>=VISUAL_THRESH
    pb=pred['boxes'][keep]; ps=pred['scores'][keep]; pl=pred['labels'][keep]
    gt=target['boxes']; gl=target['labels']; used=set(); conf=[]
    ious=box_iou(pb,gt)
    for i in range(len(pb)):
        candidates=[j for j in range(len(gt)) if j not in used and pl[i]==gl[j]]
        if candidates:
            j=max(candidates,key=lambda j:float(ious[i,j]))
            if ious[i,j]>=.5: used.add(j); conf.append(float(ps[i]))
    return len(conf),len(pb)-len(conf),len(gt)-len(conf),conf


def evaluate(name,model,img_dir,lbl_dir,device,prediction_file=None,batch=8,expected_count=None):
    paths=image_paths(img_dir)
    if expected_count is not None and len(paths)!=expected_count: raise ValueError(f'Expected {expected_count} images, got {len(paths)}')
    if {p.stem for p in paths}!={p.stem for p in Path(lbl_dir).glob('*.txt')}: raise ValueError('Image/label inventory mismatch')
    metric=make_metric(); records=[]; tp=fp=fn=0; confs=[]
    # Assert spatial dimensions on actual network input, not just on file size.
    net=model.backbone if name=='faster_rcnn' else model.model
    checked=[0]
    def check_shape(module,args):
        checked[0]+=1
        x=args[0]
        if not isinstance(x,torch.Tensor) or tuple(x.shape[-2:])!=(IMG_SIZE,IMG_SIZE): raise RuntimeError(f'{name}: wrong network input shape')
    hook=net.register_forward_pre_hook(check_shape)
    # Ultralytics AutoBackend warm-up can run a dummy tensor; its configured size is also 416.
    try:
        if name=='faster_rcnn': model.eval(); configure_frcnn(model)
        with torch.inference_mode():
            for start in range(0,len(paths),batch):
                chunk=paths[start:start+batch]
                targets=[ground_truth(p,lbl_dir) for p in chunk]
                if name=='faster_rcnn':
                    imgs=[]
                    for p in chunk:
                        with Image.open(p) as im: a=np.array(im.convert('RGB'),copy=True)
                        imgs.append(torch.from_numpy(a).permute(2,0,1).float().div(255).to(device))
                    outputs=model(imgs)
                    preds=[normalize_prediction(o['boxes'],o['scores'],o['labels']-1) for o in outputs]
                else:
                    results=model.predict(source=[str(p) for p in chunk],imgsz=IMG_SIZE,batch=batch,
                        device=str(device),conf=CONF_THRESH,iou=NMS_IOU,max_det=MAX_DETECTIONS,
                        half=False,rect=False,augment=False,verbose=False,save=False)
                    if [Path(r.path).stem for r in results]!=[p.stem for p in chunk]: raise RuntimeError('Prediction ordering mismatch')
                    preds=[normalize_prediction(r.boxes.xyxy,r.boxes.conf,r.boxes.cls) for r in results]
                if len(preds)!=len(targets): raise RuntimeError('Missing model outputs')
                metric.update(preds,targets)
                for p,pred,target in zip(chunk,preds,targets):
                    a,b,c,d=matched(pred,target); tp+=a; fp+=b; fn+=c; confs.extend(d)
                    if prediction_file is not None:
                        records.append({'image_id':p.stem,'prediction':{k:v.tolist() for k,v in pred.items()},'target':{k:v.tolist() for k,v in target.items()}})
        if not checked[0]: raise RuntimeError(f"{name}: network shape hook did not execute")
        result=metric.compute()
    finally: hook.remove()
    if prediction_file is not None:
        prediction_file=Path(prediction_file); prediction_file.parent.mkdir(parents=True,exist_ok=True)
        with prediction_file.open('x') as f: json.dump(records,f,separators=(',',':'),allow_nan=False)
    return {'N_images':len(paths),'mAP50':float(result['map_50']),'mAP5095':float(result['map']),
            'P':tp/(tp+fp) if tp+fp else 0.,'R':tp/(tp+fn) if tp+fn else 0.,
            'mean_conf':float(np.mean(confs)) if confs else 0.}
