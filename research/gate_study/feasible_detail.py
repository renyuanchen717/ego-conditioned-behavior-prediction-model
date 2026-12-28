"""Check sampling effects and compare the top trajectory with lower-ranked modes."""
from feasible_road import load,out
import json,numpy as np
def main():
    road=np.load(out/'road.npz')
    ids=road['ids']
    full=load('valid')[ids].all(1)
    mask=(road['flags'][:,:,:2].any(-1))
    dyn=load('motion')
    limits=np.array([40.,8.,5.,.25])
    motion=(dyn[:,:,:4]>limits).any(-1)
    report={}
    for name,start in [('native',1),('six',7)]:
        paths=load(name)
        counts=[]
        for i in np.array_split(ids,80):
            y=np.pad(paths[i],((0,0),(0,0),(1,0),(0,0))).astype(np.float64)
            a=np.linalg.norm(np.diff(y,n=2,axis=2)*100,axis=-1)
            counts.append(a.argmax(2)+1)
        peak=np.concatenate(counts)
        rows=[]
        for j in range(6):
            k=j+start
            high=dyn[:,k,4]>8
            rows.append(dict(edge=int(mask[:,k].sum()),motion=int(motion[:,k].sum()),
                raw_peak=int(high.sum()),at_integer_second=int(((peak[:,j]%10==0)&high).sum())))
        report[name]=rows
    a=np.load(out.parent/'test_pairs.npz')['a']
    b=np.load(out.parent/'native.npy')
    for k,i in [('ADE3',0),('ADE5',4),('ADE8',8),('minFDE8',11)]:
        ok=np.isfinite(a[:,i])&np.isfinite(b[:,i])
        report[k]=dict(n=int(ok.sum()),improve=int((a[ok,i]<b[ok,i]).sum()),worse=int((a[ok,i]>b[ok,i]).sum()))
    (out/'detail.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
