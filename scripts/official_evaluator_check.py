#!/usr/bin/env python3
"""CPU-only synthetic-mask checks. No models, real images, or training.
Requires clean local checkouts of four public evaluator repositories.
Never substitutes a reference implementation for an unavailable official one.
"""
import argparse, csv, hashlib, importlib.util, json, os, subprocess, sys, traceback
from pathlib import Path
import numpy as np

REPOS = {
    'PyIRSTDMetrics': ('https://github.com/lartpang/PyIRSTDMetrics.git', 'main', 'py_irstd_metrics/targetwise_metrics.py'),
    'BasicIRSTD': ('https://github.com/XinyiYing/BasicIRSTD.git', 'main', 'metrics.py'),
    'DNANet': ('https://github.com/YeRen123455/Infrared-Small-Target-Detection.git', 'master', 'model/metric.py'),
    'ISNet': ('https://github.com/RuiZhang97/ISNet.git', 'master', 'model/metric.py'),
}
# Static predictions, not measured official outputs. Separate the intended
# component partition from the historical area-value exclusion implementation.
PARTITION_ORDERED = {'fragment': [0,1], 'fragment_asym': [0,2], 'drift': [0,1], 'background_fragment': [5,3], 'center_shrink': [0,0], 'equal_area': [1,1], 'unequal_area': [2,2]}
PARTITION_OPDC = {**PARTITION_ORDERED, 'fragment_asym': [0,1]}
LEGACY_SOURCE = {**PARTITION_ORDERED, 'fragment': [0,0], 'background_fragment': [5,0], 'equal_area': [0,0]}

def compare(points, partition, source):
    observed = [q['U'] for q in points]
    return {'points': points, 'expected_partition_U': partition,
            'expected_source_U': source, 'observed_U': observed,
            'matches_partition_prediction': observed == partition,
            'matches_source_prediction': observed == source,
            'delta_U': observed[1] - observed[0]}

def cases(n=256):
    out = {}
    def fresh(): return np.zeros((n,n), bool), np.zeros((n,n), np.float32)
    g,p=fresh(); g[8,6:9]=True; p[8,6:9]=[.9,.4,.9]; out['fragment']=(g,p)
    g,p=fresh(); g[8,6:10]=True; p[8,6:10]=[.9,.4,.9,.9]; out['fragment_asym']=(g,p)
    g,p=fresh(); g[8,2:11]=True; p[8,2:11]=.4; p[8,2]=.9; out['drift']=(g,p)
    g,p=fresh(); g[2,2]=True; p[2,2]=.9; p[12,2:7]=[.9,.4,.9,.4,.9]; out['background_fragment']=(g,p)
    g,p=fresh(); g[6:9,6:9]=True; p[6:9,6:9]=.4; p[7,7]=.9; out['center_shrink']=(g,p)
    g,p=fresh(); g[2,2]=True; p[2,2]=p[12,12]=.9; out['equal_area']=(g,p)
    g,p=fresh(); g[2,2]=True; p[2,2]=.9; p[12,12:14]=.9; out['unequal_area']=(g,p)
    return out

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def git(root,*args): return subprocess.check_output(['git','-C',str(root),*args], text=True, stderr=subprocess.STDOUT).strip()
def provenance(root,name):
    url,branch,rel=REPOS[name]; info={'repository':name,'url':url,'branch_hint':branch,'file':rel,'commit':None,'source_sha256':None}
    p=root/name
    try:
        info['commit']=git(p,'rev-parse','HEAD')
        info['origin']=git(p,'remote','get-url','origin')
        info['dirty']=bool(git(p,'status','--porcelain','--untracked-files=no'))
        if info['dirty']: raise RuntimeError('Tracked files modified; use clean checkout')
        if not (p/rel).is_file(): raise FileNotFoundError(str(p/rel))
        info['source_sha256']=sha(p/rel)
        info['status']='READY'
    except Exception as e: info.update(status='BLOCKED',error=str(e))
    return info

def load_file(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def pyirstd(root):
    # Import directly from checked-out repository, not from a potentially different wheel.
    sys.path.insert(0,str(root.resolve()))
    from py_irstd_metrics import targetwise_metrics as m
    assert Path(m.__file__).resolve()==(root/'py_irstd_metrics/targetwise_metrics.py').resolve()
    rows={}
    for name,matcher in [('DistanceOnly',m.DistanceOnlyMatching),('OPDC_default',m.OPDCMatching)]:
        rows[name]={}
        for case,(g,p) in cases().items():
            # 10 bins includes 0.3 and 0.5. Run original internal thresholding.
            ev=m.MatchingBasedMetrics(num_bins=10,matching_method=matcher())
            ev.update(p,g); vals=ev.get(); points=[]
            for idx, exp_z in ((3, .3), (5, .5)):
                z_val = float(ev.thresholds[idx])
                if abs(z_val - exp_z) >= 1e-6 or not np.isfinite(z_val):
                    raise AssertionError(f"Unexpected threshold at idx={idx}: {z_val}")
                u=int(ev.fp_area[idx]); fa=float(vals['false_alarm'][idx]); pd=float(vals['probability_detection'][idx]); n=int(ev.total_area)
                assert n==g.size and abs(fa-u/n)<1e-10
                points.append({'z':z_val,'U':u,'Fa':fa,'Pd':pd,'matched':int(ev.tp_objs[idx]),'unmatched_components':int(ev.fp_objs[idx]),'total_area':n})
            expected = (PARTITION_OPDC if name == 'OPDC_default' else PARTITION_ORDERED)[case]
            rows[name][case] = compare(points, expected, expected)
    return rows

def legacy(root,name):
    import torch
    torch.set_num_threads(1)
    m=load_file(root/REPOS[name][2], 'audit_'+name)
    rows={}
    for case,(g,p) in cases().items():
        points=[]
        if name=='BasicIRSTD':
            for z in (.3,.5):
                e=m.PD_FA(); pred=torch.from_numpy(p>z); gt=torch.from_numpy(g)
                # Original get() expects a tensor denominator in the audited version.
                e.update(pred,gt,torch.tensor(g.shape)); pd,fa=e.get()
                points.append({'z':z,'U':int(e.dismatch_pixel),'Fa':float(fa),'Pd':float(pd),'total_area':int(e.all_pixel)})
        else:
            e=m.PD_FA(nclass=1,bins=10)
            e.update(torch.from_numpy(p*255)[None,None],torch.from_numpy(g.astype(np.int64))[None,None]); fa,pd=e.get(1)
            for i in (3,5):
                u=int(e.FA[i]); f=float(fa[i]); points.append({'z':i/10,'U':u,'Fa':f,'Pd':float(pd[i]),'true_image_area':g.size,'reported_denominator':u/f if f else None})
        partition = PARTITION_ORDERED[case]
        source = partition if name == 'BasicIRSTD' else LEGACY_SOURCE[case]
        rows[case] = compare(points, partition, source)
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repos',type=Path,default=Path('repos')); p.add_argument('--out',type=Path,default=Path('official_verification_results.json')); a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    # Validate geometry independently of official code, not an official execution.
    from skimage import measure
    fixture_rows = {}
    for name, (g,s) in cases().items():
        assert g.dtype==bool and s.shape==g.shape and np.all((s>=0)&(s<=1)) and np.all(~(s>.5)|(s>.3))
        points = []
        for z in (.3,.5):
            b = s > z
            props = measure.regionprops(measure.label(b, connectivity=2))
            points.append({'z':z, 'component_areas':[int(q.area) for q in props], 'background_fp':int((b & ~g).sum())})
        fixture_rows[name] = points
    assert [q['component_areas'] for q in fixture_rows['fragment_asym']] == [[4], [1,2]]
    assert [q['background_fp'] for q in fixture_rows['fragment_asym']] == [0,0]
    assert set(fixture_rows) == set(PARTITION_ORDERED) == set(PARTITION_OPDC) == set(LEGACY_SOURCE)
    report={'scope':'synthetic CPU evaluator checks only','fixture_check':'PASS','fixture_geometry':fixture_rows,'static_predictions_not_measurements':{'ordered_partition':PARTITION_ORDERED,'opdc_partition':PARTITION_OPDC,'legacy_source':LEGACY_SOURCE},'official_execution_status':'BLOCKED','repositories':{},'results':{}}
    for name in REPOS:
        info=provenance(a.repos,name); report['repositories'][name]=info
        if info['status']!='READY': continue
        try:
            report['results'][name]=pyirstd(a.repos/name) if name=='PyIRSTDMetrics' else legacy(a.repos/name,name)
            info['status']='EXECUTED'
            if sha(a.repos/name/info['file'])!=info['source_sha256']: raise RuntimeError('Source changed during test')
        except Exception as e: info.update(status='FAILED',error=repr(e),traceback=traceback.format_exc())
    statuses=[x['status'] for x in report['repositories'].values()]
    report['official_execution_status']='EXECUTED_ALL' if all(x=='EXECUTED' for x in statuses) else ('PARTIAL' if 'EXECUTED' in statuses else 'BLOCKED')
    comparisons = []
    for name, rows in report['results'].items():
        if name == 'PyIRSTDMetrics':
            comparisons.extend(r for matcher_rows in rows.values() for r in matcher_rows.values())
        else:
            comparisons.extend(rows.values())
    report['source_prediction_checks'] = {'observed_cases':len(comparisons), 'expected_cases':35,
        'matching_cases':sum(r['matches_source_prediction'] for r in comparisons),
        'status': ('NOT_RUN' if not comparisons else 'MISMATCH' if not all(r['matches_source_prediction'] for r in comparisons) else 'PASS' if len(comparisons)==35 and report['official_execution_status']=='EXECUTED_ALL' else 'PARTIAL')}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    csv_path=a.out.with_name('repository_commits.csv')
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['repository','url','branch_hint','file','commit','source_sha256','status','error'],extrasaction='ignore'); w.writeheader(); w.writerows(report['repositories'].values())
    print(json.dumps({k:v['status'] for k,v in report['repositories'].items()},indent=2)); print(a.out)
    return 0 if report['source_prediction_checks']['status']=='PASS' else (3 if report['source_prediction_checks']['status']=='MISMATCH' else 2)
if __name__=='__main__': raise SystemExit(main())
