"""Paired A5/A6 audit. All primary error calculations match six_fit.metrics."""
import sys,numpy as np,json
from six_eval import summarize
from a6_fit import out
from feasible_stats import derive

def flags(scene,m,mask):
    a,b=m[:,0],m[:,1]
    keys,ix=np.unique(scene[mask],return_inverse=True)
    den=np.bincount(ix)
    delta=np.bincount(ix,weights=(b[mask].astype(float)-a[mask]))
    rng=np.random.default_rng(3407)
    samples=[]
    for _ in range(40):
        take=rng.integers(len(keys),size=(50,len(keys)))
        samples.extend(100*delta[take].sum(1)/den[take].sum(1))
    return dict(n=int(mask.sum()),A5=int(a[mask].sum()),A6=int(b[mask].sum()),
                pp=100*delta.sum()/den.sum(),ci=np.percentile(samples,[2.5,97.5]).tolist())

def main(panel,study=out):
    assert study==out or panel=="val"
    folder=study/panel
    load=lambda k:np.load(folder/(k+'.npy'),mmap_mode='r')
    scene=load('scene')
    b,a=load('baseline').astype(float),load('candidate').astype(float)
    r={}
    for name,idx in [('all',load('typ')>0),('vehicle',load('typ')==1),('ped',load('typ')==2),('bike',load('typ')==3)]:
        r[name]=summarize(scene[idx],b[idx],a[idx])
    road=np.load(folder/'road.npz')
    i,hits,marks,vel=[road[k] for k in ('ids','hits','flags','vel')]
    np.testing.assert_array_equal(i,np.flatnonzero(load('typ')==1))
    assert np.all(hits[:,1:,0]==hits[:,1:2,0])
    full=load('valid')[i].all(1)
    good=~hits[:,1,0]&road['has'][:,0]
    if panel=='test':
        old=np.load(out.parent/'six_v1/feasible/road.npz')
        for k in ['hits','flags']:np.testing.assert_array_equal(old[k][:,7:],road[k][:,1:7])
    gt,y,z=map(load,['gt','native','six'])
    dyn=np.concatenate([derive(np.concatenate([gt[i[t],None],y[i[t]],z[i[t]]],1),vel[t])
                        for t in np.array_split(np.arange(len(i)),80)])
    whole=np.ones(len(i),bool)
    def measure(k,mat,mask):
        modes=mat[:,1:].reshape(len(i),2,6)
        r[k]={'top':flags(scene[i],modes[:,:,0],mask),'any':flags(scene[i],modes.any(2),mask),
              'count':modes[mask].sum((0,2)).tolist()}
        if k in ['body8','motion']:
            r[k]['gt_clean']=flags(scene[i],modes[:,:,0],mask&full&~mat[:,0])
            r[k]['gt_hit']=flags(scene[i],modes.any(2),mask&full&mat[:,0])
        print(k,*(r[k][mode][key] for mode in ['top','any'] for key in ['n','A5','A6']),flush=True)
    for h in [30,50,80]:
        measure('body'+str(h//10),(hits[:,:,1:h]&hits[:,:,2:h+1]).any(-1),good)
    measure('edge',marks[:,:,:2].any(-1),road['has'][:,0])
    measure('solid',marks[:,:,2],road['has'][:,1])
    measure('motion',(dyn[:,:,:4]>[40.,8.,5.,.25]).any(-1),whole)
    for k,j,limit in [('acc',1,8),('lat',2,5),('curvature',3,.25),('raw',4,8)]:
        measure(k,dyn[:,:,j]>limit,whole)
    if study!=out:
        for v in r.values():
            for row in v.values():
                if isinstance(row,dict) and 'A5' in row:
                    row['A61']=row.pop('A6')
                    row['A6']=row.pop('A5')
    (folder/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False))
if __name__=='__main__':main(sys.argv[1])
