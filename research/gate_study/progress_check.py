"""Paired validation of the additional slot and CUDA implementation."""
from progress_gate import summarize,hits
from progress_head import *
from progress_fast import kernel,fused,eager
from lane_model import LaneNet
import numpy as np

@torch.inference_mode()
def main():
    d=dataset('val')
    b=prep(d)
    y,p,g,v=b['y'],b['p'],d['gt'],d['valid']
    base=hits(y,g).any(1)
    full=v.all(1)
    x,a,f,s=inputs(d)
    net=trained()
    c=net.cache(x,a)
    mat=basis()
    fn=kernel()
    report={'base':summarize(y,p,g,v,base)}
    def measure(name,traj,ok):
        assert not (ok&(d['length'].amax(1)==0)).any()
        pred=torch.cat([y,torch.where(ok[:,None,None],traj,y[:,0])[:,None]],1)
        r=summarize(pred,F.pad(p,(0,1)),g,v,base)
        r['targets']=int((full&ok).sum())
        report[name]=r
        return (hits(pred,g).any(1)[:,2]&~base[:,0]&full).cpu().numpy()
    old=LaneNet().cuda().eval()
    old.load_state_dict(load(dest/'lane.pt'))
    ctrl,l=old.generate(f,b['path'],b['x'])
    z=expand(ctrl,mat)
    novel=(shape(z)[:,:,None]!=shape(y)[:,None]).all(2)
    val,idx=l.masked_fill(~(novel&b['available']),-torch.inf).max(1)
    prev=measure('old',z[torch.arange(len(y)),idx],val.isfinite())
    for name,features in [('new',f),('mask_plan',F.pad(f[:,:,:22],(0,32))),('blind',F.pad(f[:,:,:22],(0,32)))]:
        if name=='blind':
            net=trained(blind=True)
            c=net.cache(x,a)
        arc,l=net(c,features,s)
        assert (arc.diff(dim=-1)>=0).all()
        ok=(arc[...,7]<=d['length'][...,None])&(arc[...,7]>5)
        args=y.contiguous(),d['lanes'].contiguous(),arc,l.masked_fill(~ok,-torch.inf),mat
        q,j=eager(*args)
        r,i=fused(fn,*args)
        assert torch.equal(i,j),int((i!=j).sum())
        torch.testing.assert_close(q,r,atol=2e-5,rtol=1e-5)
        result=measure(name,r,i>=0)
        if name=='blind':
            report['blind_paired']=dict(added=int((conditional&~result).sum()),lost=int((result&~conditional).sum()))
        if name=='new':
            conditional=result
            assert int(result.sum())==json.loads((out/'val.json').read_text())['one']['recovered']
            scene,inv=np.unique(d['scene'].cpu().numpy(),return_inverse=True)
            change=np.bincount(inv,weights=result.astype(float)-prev)
            rng=np.random.default_rng(3407)
            boot=np.concatenate([change[rng.integers(len(scene),size=(50,len(scene)))].sum(1) for _ in range(40)])
            report['paired']=dict(added=int((result&~prev).sum()),lost=int((prev&~result).sum()),
                                  ci=np.percentile(boot,[2.5,97.5]).tolist())
    (out/'check.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
