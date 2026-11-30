"""Reproduce CPU overhead for one score formulation at a time."""
import json
import platform
import time
from pathlib import Path
import cv2
import numpy as np
from structural_reliability import estimate_structural_reliability


def run():
    cv2.setNumThreads(2)
    image=np.random.default_rng(2026).random((640,640),dtype=np.float32)
    rows=[]
    for method in ('vector','local_cosine'):
        for _ in range(5):
            estimate_structural_reliability(image,sigma=.7,method=method)
        durations=[]
        for _ in range(30):
            start=time.perf_counter()
            estimate_structural_reliability(image,sigma=.7,method=method)
            durations.append((time.perf_counter()-start)*1000)
        rows.append(dict(method=method,median_ms=float(np.median(durations)),p90_ms=float(np.percentile(durations,90))))
    report=dict(rows=rows,input='640x640 float32 synthetic luminance',repeats=30,warmups=5,
        opencv_threads=2,platform=platform.platform(),numpy=np.__version__,opencv=cv2.__version__,
        scope='fine/coarse extraction, calibration and ONE reliability method; excludes RGB/decode/YOLO/GPU',
        trainable_parameters=0,limitation='CPU wall time, not FLOPs or peak-memory measurement')
    output=Path(__file__).parent/'results_local_agreement'
    output.mkdir(exist_ok=True)
    (output/'runtime_benchmark.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':run()
