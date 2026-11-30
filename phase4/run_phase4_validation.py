"""Full official validation split smoke/box diagnostics plus stratified noise study.

All inputs are resized only when their longest side exceeds 640 pixels, matching
a bounded detector-input scale without padding. Boxes are regions, NOT contours.
No test images are decoded. A deterministic ten-per-lighting subset is corrupted.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from validate_exdark import validation_inventory
from illumination_estimator import estimate_illumination
from structural_reliability import estimate_structural_reliability, compute_structural_reliability
from noise_robustness import DEFAULT_SETTINGS, simulate_noise
from config_selection import write_csv

METHODS = ('exponential', 'vector', 'local_cosine')


def parse_boxes(text, width, height, scale):
    boxes = []
    for line in text.splitlines():
        if not line.strip() or line.startswith('%'):
            continue
        fields = line.split()
        if len(fields) < 5:
            raise ValueError('Malformed bounding-box annotation')
        x,y,w,h = map(float, fields[1:5])
        if not np.isfinite([x,y,w,h]).all() or w <= 0 or h <= 0:
            raise ValueError('Invalid bounding-box coordinates')
        # bbGt image coordinates use the MATLAB 1-based origin.
        x1,y1 = max(0,int(np.floor((x-1)*scale))), max(0,int(np.floor((y-1)*scale)))
        x2,y2 = min(width,int(np.ceil((x-1+w)*scale))), min(height,int(np.ceil((y-1+h)*scale)))
        if x2 <= x1 or y2 <= y1:
            raise ValueError('Bounding box is outside the image')
        boxes.append((fields[0],x1,y1,x2,y2))
    if not boxes:
        raise ValueError('No annotated objects')
    return boxes


def score_maps(lum):
    result = estimate_structural_reliability(lum, sigma=.7, downsample_factor=2)
    scores = {m: compute_structural_reliability(result['fine'],result['calibrated'],m) for m in METHODS}
    for score in scores.values():
        if score.shape != lum.shape or score.dtype != np.float32 or not np.isfinite(score).all() or np.any((score<0)|(score>1)):
            raise AssertionError('Invalid score map')
    return result, scores


def average(a, mask):
    return float(a[mask].mean()) if mask.any() else None


def figure(rgb, boxes, lum, result, scores, output):
    fig,axes = plt.subplots(2,3,figsize=(13,8))
    panels = [('RGB / annotated boxes (not contours)',rgb),('Fine gradient',result['fine']['magnitude']),
              ('Calibrated coarse gradient',result['calibrated']['calibrated_magnitude'])]
    panels += [(m+' R',scores[m]) for m in METHODS]
    vmax=max(.025,float(np.percentile(result['fine']['magnitude'],99)))
    for i,(title,data) in enumerate(panels):
        ax=axes.flat[i]
        ax.imshow(data, **({} if i==0 else dict(cmap='viridis',vmin=0,vmax=1 if i>=3 else vmax)))
        ax.set_title(title,fontsize=10);ax.axis('off')
        if i==0:
            for _,x1,y1,x2,y2 in boxes:
                ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='lime',linewidth=1))
    fig.tight_layout();fig.savefig(output,dpi=130);plt.close(fig)


def run(args):
    cv2.setNumThreads(2)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    selected,inventory=validation_inventory(args.metadata,args.images)
    if len(selected)!=1800:
        raise ValueError(f'Full official validation split required, found {len(selected)}')
    # Freeze subset by hash of name, independent of any score/image content.
    noise_names=set()
    for lighting in range(1,11):
        group=[r for r in selected if r['lighting']==lighting]
        group.sort(key=lambda r:hashlib.sha256(('2026'+r['file']).encode()).hexdigest())
        noise_names.update(r['file'] for r in group[:10])
    image_rows=[];object_rows=[];noise_rows=[];manifest=[];timings=[];figured=set()
    with ZipFile(args.annotations) as annotations:
        ann_index={Path(n).name.lower():n for n in annotations.namelist() if n.endswith('.txt') and '__MACOSX' not in n}
        for index,item in enumerate(selected):
            p=item['path'];key=p.name.lower()+'.txt'
            if key not in ann_index:raise ValueError(f'Missing annotation: {key}')
            bgr=cv2.imread(str(p))
            if bgr is None:raise ValueError(f'Unreadable image: {p}')
            original_h,original_w=bgr.shape[:2];scale=min(1.,640/max(original_h,original_w))
            if scale<1:bgr=cv2.resize(bgr,(round(original_w*scale),round(original_h*scale)),interpolation=cv2.INTER_AREA)
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
            annotation=annotations.read(ann_index[key])
            boxes=parse_boxes(annotation.decode(),w,h,scale)
            lum=estimate_illumination(rgb)['luminance']
            start=time.perf_counter();result,scores=score_maps(lum);timings.append((time.perf_counter()-start)*1000)
            strong=result['fine']['magnitude']>=.02
            inside=np.zeros(lum.shape,bool)
            for oi,(category,x1,y1,x2,y2) in enumerate(boxes):
                inside[y1:y2,x1:x2]=True
                local=strong[y1:y2,x1:x2]
                for method in METHODS:
                    object_rows.append(dict(file=p.name,object_index=oi,category=category,
                        area_at_640=(x2-x1)*(y2-y1),small_at_640=(x2-x1)*(y2-y1)<1024,
                        strong_gradient_pixels=int(local.sum()),method=method,
                        mean_R_on_box_gradients=average(scores[method][y1:y2,x1:x2],local)))
            for method in METHODS:
                image_rows.append(dict(file=p.name,lighting=item['lighting'],category=item['category'],method=method,
                    width=w,height=h,objects=len(boxes),mean_R=float(scores[method].mean()),
                    mean_R_inside_box_gradients=average(scores[method],strong&inside),
                    mean_R_outside_box_gradients=average(scores[method],strong&~inside)))
            manifest.append(dict(file=p.name,split=2,lighting=item['lighting'],category=item['category'],
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),annotation_sha256=hashlib.sha256(annotation).hexdigest(),
                original_width=original_w,original_height=original_h,width=w,height=h,
                noise_subset=p.name in noise_names))
            if item['lighting'] not in figured:
                figure(rgb,boxes,lum,result,scores,out/'figures'/f'light{item["lighting"]}_{p.stem}.png')
                np.savez_compressed(out/'figures'/f'light{item["lighting"]}_maps.npz',luminance=lum,
                    fine=result['fine']['magnitude'],coarse=result['calibrated']['calibrated_magnitude'],**scores)
                figured.add(item['lighting'])
            if p.name in noise_names:
                flat=result['fine']['magnitude']<=.005
                for ci,setting in enumerate(DEFAULT_SETTINGS):
                    for repeat in range(1 if setting.kind=='clean' else 3):
                        seed=2026+index*10000+ci*100+repeat
                        noisy=simulate_noise(lum,setting,seed=seed)
                        _,observed=score_maps(noisy)
                        for method in METHODS:
                            noise_rows.append(dict(file=p.name,lighting=item['lighting'],condition=setting.name,
                                method=method,seed=seed,mean_R=float(observed[method].mean()),
                                R_on_reference_strong=average(observed[method],strong),
                                R_on_reference_flat=average(observed[method],flat),
                                R_change=float(np.abs(observed[method]-scores[method]).mean())))
            if (index+1)%100==0:print(f'Validated {index+1}/1800',flush=True)
    write_csv(out/'manifest.csv',manifest);write_csv(out/'image_metrics.csv',image_rows)
    write_csv(out/'object_region_metrics.csv',object_rows);write_csv(out/'noise_metrics.csv',noise_rows)
    summary=[]
    for method in METHODS:
        for setting in DEFAULT_SETTINGS:
            subset=[r for r in noise_rows if r['method']==method and r['condition']==setting.name]
            summary.append(dict(method=method,condition=setting.name,observations=len(subset),
                **{k:float(np.mean([r[k] for r in subset if r[k] is not None])) for k in
                   ('mean_R','R_on_reference_strong','R_on_reference_flat','R_change')}))
    write_csv(out/'noise_summary.csv',summary)
    report=dict(**inventory,images_passed=len(manifest),objects=len(object_rows)//len(METHODS),
        small_objects_at_640=sum(r['small_at_640'] for r in object_rows)//len(METHODS),
        noise_images=len(noise_names),noise_observations=len(noise_rows),methods=METHODS,
        input_policy='Longest side capped at 640 with area interpolation; no upscaling or padding',
        sigma=.7,downsample_factor=2,epsilon=1e-6,local_window=3,
        median_ms_three_methods=float(np.median(timings)),p90_ms_three_methods=float(np.percentile(timings,90)),
        numpy=np.__version__,opencv=cv2.__version__,
        limitations=['Boxes are NOT contours; within-box gradients are not verified object boundaries',
                     'Outside boxes can contain genuine unannotated structures',
                     'Noise study uses processed luminance proxies, not RAW sensor calibration',
                     'No detector trained; no mAP claim',
                     'Official split used; no project-specific Phase 1 split was available'])
    (out/'validation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--metadata',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('results_full_validation'))
    run(parser.parse_args())
