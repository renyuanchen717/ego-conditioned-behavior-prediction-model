"""Fine-tune A4 through its six selected slots. Use only train scenes for selection."""
import json,torch
from torch.nn import functional as F
from joint import trained,expand,basis,weights,dest
from novel_eval import protected,shape
from independent import read
from extract import errors
from joint_fast import select

folder=dest.parent/'six_v1'
folder.mkdir(exist_ok=True)
def decode(net,motion,f,a,n,mat,fast=False):
    z,l=net(f,a)
    c,s=motion(f,a)
    scores=s.masked_fill(s.softmax(1)<.08,-torch.inf)
    y=n+expand(z,mat)
    p=l.softmax(1)
    if fast:pred=select(y,p,c,scores,mat,3.)
    else:pred=protected(y,p,c,scores,mat,3.)[0]
    return pred,p,z,l,c,s

@torch.no_grad()
def evaluate(d,ids,net,motion):
    mat=basis()
    results=[]
    for i in ids.split(8192):
        y,p,*_=decode(net,motion,d['features'][i],d['agent'][i],d['native'][i],mat,True)
        g,v=d['gt'][i],d['valid'][i]
        results.append(metrics(y,p,g,v))
    return torch.cat(results)

def metrics(y,p,g,v):
    e=errors(y,p,g,v)
    assert torch.isfinite(e).all()
    for j,h in enumerate([30,50,80]):
        for k in range(4):
            ok=v[:,h-1] if k%2 else v[:,:h].any(1)
            e[~ok,4*j+k]=torch.nan
    e[~v[:,30:50].any(1),12]=torch.nan
    e[~v[:,50:].any(1),13]=torch.nan
    r=(y-g[:,None]).norm(dim=-1)
    hit=shape(y)==shape(g[:,None])
    geo=(r.mean(-1)<=2)&(r[:,:,-1]<=4)
    flags=torch.stack([hit.any(1),geo.any(1),(hit&geo).any(1)],1).float()
    flags[~v.all(1)]=torch.nan
    return torch.cat([e,flags],1)


def fit():
    t,_=read(247,True)
    fitmask=t['scene']%10!=0
    train=fitmask.nonzero().flatten()
    hold=(~fitmask&t['reactor']).nonzero().flatten()
    teacher,prior=trained('joint'),trained('motion')
    mat=basis()
    with torch.no_grad():
        z,l=teacher(t['features'],t['agent'])
        labels=shape(t['gt'][:,None]).flatten()
        w=weights(t['valid'])
        complete=t['valid'].all(1)
        freq=labels[fitmask&complete].bincount(minlength=7)
        scale=(freq.max()/freq.clamp_min(1)).pow(.35).clamp_max(6)
        base=evaluate(t,hold,teacher,prior).double().nanmean(0)
    print('train,hold',len(train),len(hold),base.tolist(),flush=True)
    report={'base':base.tolist()}
    best=-1e9
    for role in ['six','hard']:
        torch.manual_seed(3407)
        net,motion=trained('joint'),trained('motion')
        params=list(net.parameters())+list(motion.parameters())
        opt=torch.optim.AdamW(params,lr=.00025,fused=True)
        for epoch in range(1,9):
            if epoch==6:opt.param_groups[0]['lr']*=.25
            for i in train[torch.randperm(len(train),device='cuda')].split(4096):
                y,p,u,s,c,h=decode(net,motion,t['features'][i],t['agent'][i],t['native'][i],mat)
                idx=torch.arange(len(i),device='cuda')
                gt=t['gt'][i]
                err=(y-gt[:,None]).norm(dim=-1)
                cost=(err*w[i,None]).sum(2)
                gap=(cost.detach()[:,:,None]-cost.detach()[:,None]).clamp(0,10)
                rank=(gap*F.softplus(s[:,:,None]-s[:,None])).mean((1,2))
                top=s.detach().argmax(1)
                reg=cost.amin(1)+.20*cost[idx,top]
                if role=='hard':
                    # Reactor emphasis and a smooth bonus for hitting both geometry limits.
                    value=(err.mean(-1)-2).sigmoid()+((err[:,:,-1]-4)/2).sigmoid()
                    reg=reg+.35*value.amin(1)*complete[i]
                    factor=1+t['reactor'][i].float()
                else:factor=1.
                j=labels[i]
                aux=((expand(c[idx,j],mat)-gt).norm(dim=-1)*w[i]).sum(1)*scale[j]
                aux=(aux+F.cross_entropy(h,j,reduction='none'))*complete[i]
                anchor=.04*(u-z[i]).square().mean()+.015*(s-l[i]).square().mean()
                loss=((reg+rank+.1*aux)*factor).mean()+anchor
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,5.)
                opt.step()
            if epoch in [1,3,5,8]:
                r=evaluate(t,hold,net,motion).double().nanmean(0)
                key=role+str(epoch)
                report[key]=r.tolist()
                gain=1-r[:14]/base[:14]
                score=sum(float(gain[k])*v for k,v in [(12,.30),(8,.20),(9,.10),(2,.05),(6,.10),(10,.15),(11,.10)])+float(r[16]-base[16])
                print(key,score,r[[12,8,10,11,14,16]].tolist(),flush=True)
                if score>best:
                    best=score
                    report['choice']=key
                    torch.save(dict(joint=net.state_dict(),motion=motion.state_dict()),folder/'selected.pt')
                (folder/'hold.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':fit()
