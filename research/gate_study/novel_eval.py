"""Analysis of proposals and one-slot insertion at fixed A2 top-1."""
import json
import torch
import numpy as np
from novel import Proposal,basis,frozen,expand,load,dest,out
from mode_coverage import classify

def select(y,p,ctrl,score,mat):
    # Protect A2 winner, even for tied logits. An inserted path inherits the slot mass.
    ar=torch.arange(len(y),device=y.device)
    top=p.argmax(1)
    slot=p.scatter(1,top[:,None],2.).argmin(1)
    knots=y[:,:,9::10]
    gap=(knots-knots[ar,slot,None]).norm(dim=-1)
    similar=(gap.mean(-1)<=2)&(gap[:,:,-1]<=4)
    duplicate=similar.sum(1)>1
    z=ctrl[ar,score.argmax(1)]
    candidate=expand(z,mat)
    change=(torch.arange(6,device=y.device)[None]==slot[:,None])&duplicate[:,None]
    return torch.where(change[:,:,None,None],candidate[:,None],y),duplicate,candidate

def proposal(name):
    net=Proposal(name=='plan').cuda().eval()
    net.load_state_dict(load(dest/(name+'.pt')))
    return net

def shape(y):
    end=y[:,:,-1:]
    far=(y-end).square().sum(-1)>=16
    steps=torch.arange(1,81,device=y.device)
    last=(far*steps).amax(2)
    prev=y.gather(2,(last-1).clamp_min(0)[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
    dx,dy=(end.squeeze(2)-prev*(last>0)[:,:,None]).unbind(-1)
    angle=torch.rad2deg(torch.atan2(dy,dx))
    lateral=end[:,:,0,1]
    label=1+(lateral>=3).long()+2*(lateral<=-3).long()
    label=torch.where(angle.abs()>=35,4+(angle<0).long(),label)
    label=torch.where(angle.abs()>=145,6,label)
    return torch.where(y.square().sum(-1).amax(2)<=4,0,label)

def protected(y,p,ctrl,score,mat,limit=1.5):
    ar=torch.arange(len(y),device=y.device)
    z=expand(ctrl,mat)
    labels=shape(torch.cat((y,z),1))
    old=labels[:,:6]
    novel=(labels[:,6:,None]!=old[:,None]).all(2)
    pick=score.masked_fill(~novel,-torch.inf).argmax(1)
    knots=y[:,:,9::10].flatten(2)
    dist=torch.cdist(knots,knots)/8**.5
    valid=(p[:,:,None]<p[:,None,:])&(p[:,:,None]<.1)&(old[:,:,None]==old[:,None,:])
    gap,slot=dist.masked_fill(~valid,torch.inf).amin(2).min(1)
    use=(gap<=limit)&(novel&torch.isfinite(score)).any(1)
    change=(torch.arange(6,device=y.device)[None]==slot[:,None])&use[:,None]
    return torch.where(change[:,:,None,None],z[ar,pick,None],y),use

def compact(y,p,ctrl,score,mat,limit=.75):
    """Replace only a near-duplicate. Rank proposals by predicted gain and separation."""
    ar=torch.arange(len(y),device=y.device)
    knots=y[:,:,9::10].flatten(2)
    dist=torch.cdist(knots,knots)/8**.5
    valid=(p[:,:,None]<p[:,None,:]) & (p[:,:,None]<.1)
    gap,slot=dist.masked_fill(~valid,torch.inf).amin(2).min(1)
    separation=torch.cdist(ctrl.flatten(2),knots).amin(2)/8**.5
    pick=(score.sigmoid()*separation.clamp(max=4)).argmax(1)
    z=expand(ctrl[ar,pick],mat)
    use=(gap<=limit)&(separation[ar,pick]>gap)
    change=(torch.arange(6,device=y.device)[None]==slot[:,None])&use[:,None]
    return torch.where(change[:,:,None,None],z[:,None],y),use

@torch.inference_mode()
def evaluate():
    from study import data
    from independent import join,batches
    d=data(31)
    blocks=list(batches('val',31))
    join(d,{k:torch.cat([b[k] for b in blocks]).cuda() for k in blocks[0]})
    rank,offset=frozen()
    mat=basis()
    f,a=d['features'],d['agent']
    y=d['native']+expand(offset(f,a).reshape(-1,6,8,2),mat)
    p=(f[:,:,0]+rank(f,a).squeeze(-1)).softmax(1)
    idx=torch.arange(len(p),device=p.device)
    top=p.argmax(1)
    valid=d['valid']
    gt=d['gt']
    report={}
    for key,group in [('reactor',d['reactor']),('bg',~d['reactor'])]:
        full=group&valid.all(1)
        truth=classify(gt[full].cpu().numpy())
        rows={}
        def metrics(name,pred):
            err=(pred-gt[:,None]).norm(dim=-1)
            z=err[full]
            match=classify(pred[full].cpu().numpy())==truth[:,None]
            geo=((z.mean(-1)<=2)&(z[:,:,-1]<=4)).cpu().numpy()
            hit=match.any(1)
            ok=(geo&match).any(1)
            r=dict(n=int(group.sum()),complete=int(full.sum()),coverage=int(hit.sum()),joint=int(ok.sum()),
                   geo=int(geo.any(1).sum()))
            for h in (30,50,80):
                v=valid[:,:h]
                m=group&v.any(1)
                ade=(err[:,:,:h]*v[:,None]).sum(-1)/v.sum(1).clamp_min(1)[:,None]
                r[f'minADE{h//10}']=float(ade[m].amin(1).mean())
                r[f'minFDE{h//10}']=float(err[group&v[:,-1],:,h-1].amin(1).mean())
            if name!='A2':
                r.update(recovered=int((hit&~old).sum()),lost=int((~hit&old).sum()),
                         recovered_close=int((ok&~old).sum()),joint_lost=int((~ok&previous).sum()))
            rows[name]=r
            return hit,ok
        old,previous=metrics('A2',y)
        for name in ('blind','plan'):
            net=proposal(name)
            ctrl,score=net(net.inputs(f,a))
            fixed,changed,best=select(y,p,ctrl,score,mat)
            assert torch.equal(fixed[idx,top],y[idx,top]) and torch.isfinite(fixed).all()
            metrics(name+'_10',torch.cat((y,expand(ctrl,mat)),1))
            metrics(name+'_7',torch.cat((y,best[:,None]),1))
            metrics(name+'_6',fixed)
            rows[name+'_6']['insertions']=int(changed[group].sum())
            for lim in (1.,1.5,2.):
                fixed,changed=protected(y,p,ctrl,score,mat,lim)
                assert torch.equal(fixed[idx,top],y[idx,top])
                key6=f'{name}_protected_{lim}'
                metrics(key6,fixed)
                rows[key6]['insertions']=int(changed[group].sum())
                if lim==1.5:
                    if __import__("os").getenv("CHECK_FAST")=="1":
                        from novel_fast import fast
                        assert torch.equal(fixed,fast(y,p,ctrl,score,mat))
                    for turn,lat,stop in [(25,2,1.5),(45,4,2.5)]:
                        truth=classify(gt[full].cpu().numpy(),turn,lat,stop)
                        hb=(classify(y[full].cpu().numpy(),turn,lat,stop)==truth[:,None]).any(1)
                        hc=(classify(fixed[full].cpu().numpy(),turn,lat,stop)==truth[:,None]).any(1)
                        rows[key6][f'alt_{turn}']=[int((~hb&hc).sum()),int((hb&~hc).sum())]
                    truth=classify(gt[full].cpu().numpy())
            for lim in (.4,.75,1.):
                fixed,changed=compact(y,p,ctrl,score,mat,lim)
                assert torch.equal(fixed[idx,top],y[idx,top])
                key6=f'{name}_compact_{lim}'
                metrics(key6,fixed)
                rows[key6]['insertions']=int(changed[group].sum())
        report[key]=rows
        for label,row in rows.items():print(key,label,row)
    (dest/'val.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':evaluate()
