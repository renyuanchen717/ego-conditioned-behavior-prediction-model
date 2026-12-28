"""Vehicle-only historical test. Descriptive thresholds, not certification."""
import json,numpy as np
from feasible_road import load,out
def norm(x):return np.sqrt((x*x).sum(-1))

def derive(y,v0):
    path=np.pad(y,((0,0),(0,0),(1,0),(0,0))).astype(np.float64)
    # Every 100 ms, use two neighboring 500 ms intervals.
    vel=(path[:,:,5:]-path[:,:,:-5])*2
    before,after=vel[:,:,:-5],vel[:,:,5:]
    mid=(before+after)/2
    speed=norm(mid)
    acc=(after-before)*2
    lateral=np.abs(acc[...,1]*mid[...,0]-acc[...,0]*mid[...,1])/speed.clip(.01)
    lateral[speed<2]=0
    curvature=np.where(speed>=3,lateral/(speed.clip(.01)**2),0)
    return np.stack([norm(vel).max(-1),norm(acc).max(-1),lateral.max(-1),curvature.max(-1),
                     norm(np.diff(path,n=2,axis=2)*100).max(-1),
                     norm(vel[:,:,0]-v0[:,None])],-1)

def main():
    d=np.load(out/'road.npz')
    ids,flags,has,vel=[d[k] for k in ('ids','flags','has','vel')]
    full=load('valid')[ids].all(1)
    gt,native,six=map(load,['gt','native','six'])
    dyn=np.concatenate([derive(np.concatenate([gt[ids[b],None],native[ids[b]],six[ids[b]]],1),vel[b])
                        for b in np.array_split(np.arange(len(ids)),80)])
    assert np.isfinite(dyn[full]).all()
    limits={'speed':40.,'acc':8.,'lateral':5.,'curvature':.25,'raw_acc':8.,'start_delta':3.}
    report={}
    cases={}
    def measure(name,mask,ok):
        panel={}
        for key,m in [('all',ok),('complete',ok&full)]:
            r={'n':int(m.sum())}
            if key=='complete':r['gt']=int(mask[m,0].sum())
            for tag,start in [('ndp',1),('a5',7)]:
                v=mask[m,start:start+6]
                item=dict(top=int(v[:,0].sum()),modes=int(v.sum()),any=int(v.any(1).sum()),all=int(v.all(1).sum()))
                if key=='complete':
                    item['top_gt_clean']=int((v[:,0]&~mask[m,0]).sum())
                r[tag]=item
            a,b=mask[m,1],mask[m,7]
            r['added']=int((b&~a).sum())
            r['removed']=int((a&~b).sum())
            panel[key]=r
        report[name]=panel
    edge=flags[:,:,:2].any(-1)
    for j,name in enumerate(['boundary','median','solid']):measure(name,flags[:,:,j],has[:,int(j==2)])
    measure('edge',edge,has[:,0])
    hits=d['hits']
    assert np.all(hits[:,1:,0]==hits[:,1:2,0])
    assert np.all(hits[full,0,0]==hits[full,1,0])
    clean_start=has[:,0]&~hits[:,1,0]
    for h in [30,50,80]:
        sustained=(hits[:,:,1:h]&hits[:,:,2:h+1]).any(-1)
        measure('body'+str(h//10),sustained,clean_start)
    for j,(key,limit) in enumerate(limits.items()):
        x=dyn[:,:,j]
        measure(key,x>limit,np.ones(len(ids),bool))
        report[key]['limit']=limit
        report[key]['quantiles']={k:np.percentile(x[full,t],[50,95,99]).tolist() for k,t in [('gt',0),('ndp',1),('a5',7)]}
        q=np.percentile(x[full,0],99)
        measure(key+'_gt99',x>q,np.ones(len(ids),bool))
    bad=(dyn[:,:,:4]>np.array(list(limits.values())[:4])).any(-1)
    measure('motion',bad,np.ones(len(ids),bool))
    measure('edge_or_motion',bad|edge,has[:,0])
    for name,m in [('edge',edge),('motion',bad),('body',sustained&clean_start[:,None]) ]:
        ind=np.flatnonzero(full&m[:,7]&~m[:,1]&~m[:,0])
        cases[name]=[dict(scene=format(int(load('scene')[ids[j]]),'x'),uid=int(load('uid')[ids[j]]),
                          metrics=dyn[j,7].tolist(),flags=flags[j,7].tolist()) for j in ind[:10]]
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    (out/'examples.json').write_text(json.dumps(cases,indent=2))
    np.save(out/'motion.npy',dyn)
    for name,r in report.items():
        v=r['complete']
        print(name,v['n'],v['gt'],*[v[k]['top'] for k in ('ndp','a5')],v['a5']['any'],v['a5']['modes'])
if __name__=='__main__':main()
