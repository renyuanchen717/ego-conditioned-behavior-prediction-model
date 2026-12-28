"""Map consistency for class-specific proposals. Only vehicle rows use map inputs."""
import json,torch
from lane_static import Static,pack
from lane_model import dest,load,basis,context,trained,expand,shape,knots,protected
from joint_fast import select,shared
from extract import errors

def prepare(net,n,p,lanes,length,speed,mat):
    prior=context(n,lanes,length)
    delta=expand(net(n,prior,speed,p),mat)
    # Estimate the route distance from native trajectories, independently of each plan.
    arc=torch.diff(n[:,:,9::10],dim=2,prepend=torch.zeros_like(n[:,:,:1])).norm(dim=-1).cumsum(-1)
    progress=(p[:,:,None]*arc).sum(1,keepdim=True).expand(-1,6,-1)
    route=knots(lanes,progress)
    valid=(length>=progress[:,:,-1])&(progress[:,:,-1]>5)
    classes=shape(expand(route,mat))
    supported=((classes[:,:,None]==torch.arange(7,device=n.device))&valid[:,:,None]).any(1)
    return delta,supported

def score(logits,supported,cut):
    threshold=torch.where(supported,cut,.08)
    return logits.masked_fill(logits.softmax(-1)<threshold,-torch.inf)

@torch.inference_mode()
def evaluate():
    d=pack('val')
    mat=basis()
    net=Static().cuda()
    net.load_state_dict(load(dest/'static.pt'))
    n=d['native']
    p=d['p']
    g,v=d['gt'],d['valid']
    full=v.all(1)
    truth=shape(g[:,None])
    delta,support=prepare(net,n,d['x'][3],d['lanes'],d['length'],d['speed'],mat)
    ctrl,s=trained('motion')(d['features'],d['agent'])
    assert torch.equal(ctrl,d['ctrl'])
    result={}
    snapshots={}
    for name,mask,cut in [('base',support,.08),('static',support,.08)]+[(k+'_'+str(c),m,c) for c in [.04,.055,.07] for k,m in [('all',torch.ones_like(support)),('map',support)]]:
        scores=score(s,mask,cut)
        y=d['y'] if name=='base' else d['y']+delta
        pred=select(y,p,ctrl,scores,mat,3.)
        check,use=protected(y,p,ctrl,scores,mat,3.)
        assert torch.equal(pred,check)
        if name=='base':original=pred
        if name.startswith('map'):
            miss=d['length'].amax(1)==0
            assert torch.equal(pred[miss],original[miss])
        e=errors(pred,p,g,v)
        assert torch.isfinite(e).all()
        for i,h in enumerate([30,50,80]):
            e[~v[:,:h].any(1),4*i:4*i+4]=torch.nan
            for k in [1,3]:e[~v[:,h-1],4*i+k]=torch.nan
        for i,(lo,hi) in enumerate([(30,50),(50,80)]):e[~v[:,lo:hi].any(1),12+i]=torch.nan
        labels=shape(pred)
        dist=(pred-g[:,None]).norm(dim=-1)
        geo=(dist.mean(2)<=2)&(dist[:,:,-1]<=4)
        hit=labels==truth
        flags=torch.stack([hit.any(1),geo.any(1),(hit&geo).any(1)],1)
        if name=='base':ref=flags
        nms=[k+str(h) for h in (3,5,8) for k in ('ADE','FDE','minADE','minFDE')]+['ADE3_5','ADE5_8']
        r=dict(zip(nms,e.double().nanmean(0).tolist()))
        r.update(coverage=int(flags[full,0].sum()),joint=int(flags[full,2].sum()),geo=int(flags[full,1].sum()),
                gains=(flags[full]&~ref[full]).sum(0).tolist(),loss=(~flags[full]&ref[full]).sum(0).tolist(),
                good=int((full&~ref[:,0]&flags[:,2]).sum()),active=int(use.sum()))
        print(name,*[round(r[k],6) for k in ('ADE3','ADE5','ADE8','minADE8','minFDE8','coverage','geo','joint','good')])
        snapshots[name]=(e.cpu(),flags.cpu())
        result[name]=r
    torch.save(dict(scene=d['scene'].cpu(),uid=d['uid'].cpu(),full=full.cpu(),rows=snapshots),dest/'shared_pairs.pt')
    (dest/'shared.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':evaluate()
