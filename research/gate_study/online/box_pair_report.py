"""Observed input states at each planner tick. No claims about full scenario scores."""
import json,sys,numpy as np
from box_cases import work

def panel(folder,apply):
    assert int((folder/'prefix.ok').read_text())==20
    steps=list(map(json.loads,(folder/'steps.jsonl').open()))
    assert len(steps)==20
    obs=np.asarray([s['ego_sample'] for s in steps])
    dt=np.diff(obs[:,0])
    assert (dt>0).all() and np.isfinite(obs).all()
    acceleration=np.diff(obs[:,3])/dt
    b=[s['box_pair'] for s in steps if s['box_pair'] is not None]
    assert all(t['applied']==apply for t in b)
    mat=[t for t in b if t['d5']>=.5 and t['advantage']>=.001]
    transitions=[s['iteration'] for s in steps if s['box_pair'] and s['box_pair']['d5']>=.5
                 and s['box_pair']['advantage']>=.001 and s['selected']==s['box_pair']['after']]
    summary=dict(elapsed=float(obs[-1,0]-obs[0,0]),distance=float(np.linalg.norm(np.diff(obs[:,1:3],axis=0),axis=1).sum()),
                 speed_end=float(obs[-1,3]),min_accel=float(acceleration.min()),
                 low_ticks=int((obs[:,3]<.5).sum()),decel_intervals=int((acceleration < -2).sum()),
                 changed=sum(t['before']!=t['after'] for t in b),material=len(mat),
                 followed=transitions,transfer=int(sum(np.max(np.subtract(t['new_risk'],t['base_risk']))>.05 for t in mat)),
                 road_intervention=sum(s['road_intervention'] for s in steps))
    return summary,steps,obs

def run(control,apply):
    out={}
    for flag in sorted(control.glob('*/*/prefix.ok')):
        path=flag.parent
        a,s,x=panel(path,False)
        b,t,y=panel(apply/path.relative_to(control),True)
        np.testing.assert_allclose(x[:,0],y[:,0],rtol=0,atol=1e-5)
        np.testing.assert_allclose(x[0],y[0],rtol=0,atol=1e-5)
        first=lambda key:next((i for i,(u,v) in enumerate(zip(s,t)) if u[key]!=v[key]),None)
        z=dict(control=a,apply=b,delta=b['distance']-a['distance'],max_gap=float(np.linalg.norm(x[:,1:3]-y[:,1:3],axis=1).max()),
               first_raw=first('raw_hash'),first_selected=first('selected_hash'))
        out[path.name]=z
        print(path.name,*[round(v,4) for v in [a['distance'],b['distance'],z['delta'],z['max_gap'],a['min_accel'],b['min_accel']]],
              a['low_ticks'],b['low_ticks'],a['decel_intervals'],b['decel_intervals'],z['first_raw'],z['first_selected'],len(b['followed']))
    assert len(out)==6
    (apply/'pair_summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run(work/sys.argv[1],work/sys.argv[2])
