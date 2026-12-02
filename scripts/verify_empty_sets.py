"""CPU synthetic boundary check. Supply the original pinned repository directory."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
repo=Path(sys.argv[1]).resolve()
src=repo/'py_irstd_metrics/targetwise_metrics.py'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='3ca085a1552c8c1ca920af4212b752f372485818aac30061183b056a623796d1'
sys.path.insert(0,str(repo))
from py_irstd_metrics import targetwise_metrics as m
assert Path(m.__file__).resolve()==src
rows=[]
for ng,npred in [(0,0),(0,1),(1,0),(1,1)]:
 g=np.zeros((16,16),bool);p=np.zeros((16,16),np.float32)
 if ng:g[5,5]=1
 if npred:p[5,5]=.9
 for cls in [m.DistanceOnlyMatching,m.OPDCMatching]:
  ev=m.MatchingBasedMetrics(num_bins=1,matching_method=cls());ev.update(p,g)
  rows.append(dict(gt=ng,pred=npred,strategy=cls.__name__,**{k:int(getattr(ev,k)[0]) for k in ('tp_objs','fp_objs','fn_objs','fp_area')}))
print(json.dumps(rows,indent=2))
