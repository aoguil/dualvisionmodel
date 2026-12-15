"""Summarize DV_PROFILE_FRAMES logs. Columns are in microseconds."""
from pathlib import Path
import sys
import numpy as np

for path in sys.argv[1:]:
    log = Path(path).read_text()
    if "normalizing out-of-domain" in log or "HARDWARE (V4L2 + RKNN)" not in log:
        raise ValueError("Unverified timing source")
    a = np.array([[int(v) for v in line.split()[1:]] for line in log.splitlines()
                  if line.startswith('DVPERF ')])
    secs=(a[-1,4]-a[0,4])/1e6
    both=a[:,5:7].all(axis=1)
    print(path,len(a),round(secs,3),'seconds',round((len(a)-1)/secs,3),'fps',
          both.sum(),'both',np.bincount(a[:,9]),'states')
    for label,b in [('all',a),('both',a[both])]:
        if not len(b):
            continue
        print(label,'p50/p95 ms capture-to-result, compute, pair wait',
              np.percentile(np.array([b[:,4]-b[:,:2].min(1),b[:,4]-b[:,2],
                                      b[:,2]-b[:,:2].min(1)])/1000,[50,95],axis=1).round(2))
