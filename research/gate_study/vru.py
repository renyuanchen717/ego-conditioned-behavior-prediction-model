"""Type-specific output projections on frozen A4 embeddings."""
import torch,json
from torch import nn
import torch.nn.functional as F
from novel import frozen
from joint import trained,basis,expand,weights,load,dest as joint_dir
from novel_eval import protected,shape
dest=joint_dir.parent/'vru_v1'

def hidden(net,f,a):
    h=net.mode(f)
    z=torch.cat([h.mean(1),net.scene(a)],1)
    return net.head[:2](torch.cat([h,z[:,None].expand(-1,6,-1)],2))

class Typed(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=trained('joint')
        self.extra=nn.Linear(128,34).cuda()
        self.extra.load_state_dict(load(dest/'typed.pt'))
    def forward(self,f,a):
        h=hidden(self.net,f,a)
        base=self.net.head[2](h)
        # Columns 19..21 are the original type indicators; vehicles get zero delta.
        u=base+(self.extra(h).view(-1,6,2,17)*f[:,:,20:22,None]).sum(2)
        return u[:,:,1:].reshape(-1,6,8,2),u[:,:,0]+f[:,:,0]

def subset(d,m):
    return {k:d[k][m] for k in ('typ','gt','valid','agent','features','native','reactor','scene')}

@torch.no_grad()
def score(d,z,l,use=True):
    from extract import errors
    n,g,v=d['native'],d['gt'],d['valid']
    y=n+expand(z,basis())
    p=l.softmax(1)
    if use:
        ctrl,s=d['motion']
        y,_=protected(y,p,ctrl,s.masked_fill(s.softmax(1)<.08,-torch.inf),basis(),3.)
    e=errors(y,p,g,v)
    r={}
    full=v.all(1)
    match=shape(y)==shape(g[:,None])
    dist=(y-g[:,None]).norm(dim=-1)
    ok=(dist.mean(2)<=2)&(dist[:,:,-1]<=4)
    for key,m in [('reactor',d['reactor']),('background',~d['reactor'])]:
        row={'n':int(m.sum()),'full':int((m&full).sum()),'covered':int((m&full&match.any(1)).sum()),
             'joint':int((m&full&(match&ok).any(1)).sum())}
        for i,h in enumerate([30,50,80]):
            for j,k in enumerate(['ADE','FDE','minADE','minFDE']):
                idx=m&(v[:,h-1] if j%2 else v[:,:h].any(1))
                row[k+str(h//10)]=float(e[idx,4*i+j].mean())
        for i,(a,b) in enumerate([(30,50),(50,80)]):
            row[f'ADE{a//10}_{b//10}']=float(e[m&v[:,a:b].any(1),12+i].mean())
        r[key]=row
    return r

def prep(net,motion,d):
    f,a=d['features'],d['agent']
    with torch.no_grad():
        h=hidden(net,f,a)
        d['h']=h
        d['base']=net.head[2](h)
        d['motion']=motion(f,a)

def decode(d,u):
    return u[:,:,1:].reshape(-1,6,8,2),u[:,:,0]+d['features'][:,:,0]

def baselines(d,rank,offset):
    f,a=d['features'],d['agent']
    with torch.no_grad():
        return {'native':score(d,torch.zeros_like(d['base'][:,:,1:]).reshape(-1,6,8,2),f[:,:,0],False),
            'A2':score(d,offset(f,a).reshape(-1,6,8,2),f[:,:,0]+rank(f,a).squeeze(-1),False),
            'A4':score(d,*decode(d,d['base']))}

def fit(d,hold,kind):
    torch.manual_seed(3407)
    layer=nn.Linear(128,17).cuda()
    nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    opt=torch.optim.AdamW(layer.parameters(),lr=.001,fused=True)
    w=weights(d['valid'])
    mat=basis()
    checkpoints=[]
    for ep in range(18):
        if ep==12:opt.param_groups[0]['lr']*=.3
        for i in torch.randperm(len(w),device='cuda').split(256):
            u=layer(d['h'][i])
            z=d['base'][i]+u
            logits=z[:,:,0]+d['features'][i,:,0]
            knots=z[:,:,1:].reshape(-1,6,8,2)
            pred=d['native'][i]+expand(knots,mat)
            cost=((pred-d['gt'][i,None]).norm(dim=-1)*w[i,None]).sum(-1)
            c=cost.detach()
            gap=(c[:,:,None]-c[:,None,:]).clamp(0,10)
            rank=(gap*F.softplus(logits[:,:,None]-logits[:,None,:])).mean((1,2))
            top=logits.detach().argmax(1)
            loss=cost.min(1).values+.3*cost.gather(1,top[:,None])[:,0]+rank
            if kind=='focus':loss=loss*(1+2*d['reactor'][i])
            loss=loss.mean()+.02*u.square().mean()+.01*knots.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep+1 in (3,9,18):
            with torch.no_grad():
                metrics=score(hold,*decode(hold,hold['base']+layer(hold['h'])))
                checkpoints.append((f'{kind}_{ep+1}',metrics,{k:v.detach().cpu().clone() for k,v in layer.state_dict().items()}))
    return checkpoints

def objective(rows,ref):
    def value(x,y):
        return sum(w*x[k]/y[k] for k,w in [('ADE3',.25),('ADE5',.25),('ADE8',.2),('FDE8',.1),('minADE8',.1),('minFDE8',.1)])
    return sum(w*value(rows[k],ref[k]) for k,w in [('reactor',.75),('background',.25)])

def main():
    t={k:v.cuda() for k,v in load(dest/'train.pt').items()}
    net,motion=trained('joint'),trained('motion')
    rank,offset=frozen()
    report={}
    selected=[]
    for typ in (2,3):
        m=t['typ']==typ
        d=subset(t,m&(t['scene']%10!=0))
        hold=subset(t,m&(t['scene']%10==0))
        prep(net,motion,d);prep(net,motion,hold)
        r=baselines(hold,rank,offset)
        opts=fit(d,hold,'balanced')+fit(d,hold,'focus')
        r.update({name:item for name,item,_ in opts})
        values={name:objective(item,r['A4']) for name,item in r.items()}
        key=min(['A4']+[o[0] for o in opts],key=values.get)
        state={name:weights for name,_,weights in opts}.get(key)
        if state is None:state={k:torch.zeros_like(v) for k,v in opts[0][2].items()}
        selected.append(state)
        report[typ]=dict(selected=key,objectives=values,metrics=r)
        print(typ,key,values,flush=True)
    torch.save({k:torch.cat([s[k] for s in selected]) for k in selected[0]},dest/'typed.pt')
    (dest/'hold.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
