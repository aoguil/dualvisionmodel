"""Compare motor observation gates on identical recorded board frames."""
from collections import Counter
from itertools import groupby
import sys
from pathlib import Path
import numpy as np

def runs(values):
    lengths = [sum(1 for _ in group) for accepted,group in groupby(values) if accepted]
    return dict(total=sum(lengths), longest=max(lengths,default=0),
                after_three=sum(max(0,x-2) for x in lengths))

def continuity(perf, accepted):
    stamps = np.array([row[:2] for row in perf], dtype=np.int64)
    delta = np.diff(stamps, axis=0)
    fresh = np.r_[True, (delta > 0).all(axis=1)]
    adjacent = np.r_[False, (delta <= 50000).all(axis=1)] & fresh
    missed = max(0, int(np.rint(delta / (1e6 / 30)).sum(axis=0).max()) + 1 - len(stamps))
    start = None
    best = 0
    good = fresh & accepted
    for i, valid in enumerate(good):
        if not valid:
            start = None
            continue
        if start is None or not adjacent[i]:
            start = i
        best = max(best, int(min(stamps[i] - stamps[start])))
    return dict(valid=int(good.sum()), pairs=len(good), missed_est=missed,
                percent=round(100 * int(good.sum()) / len(good), 3),
                slot_percent=round(100 * int(good.sum()) / (len(good) + missed), 3),
                longest_s=best / 1e6)


def report(path):
    lines = Path(path).read_text().splitlines()
    obs = [x.split()[1:] for x in lines if x.startswith('DVOBS ')]
    perf = [x.split()[1:] for x in lines if x.startswith('DVPERF ')]
    if len(obs)!=len(perf) or not obs:
        raise ValueError("Requires complete per-pair observation and timing records")
    prev,cur,causes=[],[],Counter()
    for row in obs:
        face,state,count,skew,mask,flags,*tail=row
        mode=int(tail[-1])
        valid=mode>0
        cur.append(valid)
        prev.append(bool(int(tail[-2])) if len(row)==13 else
                    valid and state in ('2','3') and not int(flags)&32 and
                    ((int(mask)>>4)&7).bit_count()>=2)
        cause=('missing' if face=='0' else 'state' if state not in ('1','2','3')
               else 'sync' if float(skew)>20 else 'support' if int(count)<6
               else 'nose' if ((int(mask)>>4)&7).bit_count()<2 and not mode
               else 'other' if not mode else {1:'direct', 2:'assisted', 3:'framing'}[mode])
        causes[cause]+=1
    print(path,dict(causes))
    print('prior gate' if len(obs[0])==13 else 'prior gate estimate',runs(prev),
          'current observations',runs(cur))
    print('all observations', continuity(perf, cur))
    print('without framing', continuity(perf, [int(row[-1]) in (1, 2) for row in obs]))
    print('direct only', continuity(perf, [int(row[-1]) == 1 for row in obs]))
    print('median skew ms',np.median([float(x[3]) for x in obs]))
    print(*[l for l in lines if l.startswith('AA55 stopped')])

if __name__=='__main__':
    for path in sys.argv[1:]:
        report(path)
