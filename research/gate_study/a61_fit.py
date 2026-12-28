"""A6.1, vehicle-only fine tuning with 10 Hz minimum-distance supervision."""
from a6_fit import (out,check,score,dataset,np,torch,F,decode,weights,margin,violations,json)
from a6_eval import predictor
from a61_cache import dest
windows=[(30,50),(50,80)]

def separation(path,ego):
    return (path-ego).norm(dim=-1)

def closest(dist):
    return torch.stack([dist[:,l:h].amin(1) for l,h in windows],1)

def risk_loss(path,ego,truth):
    d=closest(separation(path,ego))
    t=closest(truth)
    weight=torch.exp(-.5*((t-4)/2).square())*d.new_tensor([1.,.6])
    eligible=torch.stack([truth[:,:l].amin(1)>4 for l,_ in windows],1)
    return (weight*eligible*F.smooth_l1_loss(d,t,reduction='none',beta=.5)).sum()/((weight*eligible).sum().clamp_min(1))

@torch.no_grad()
def rates(y,g,v,e):
    truth=separation(g,e)
    alarm=closest(separation(y,e))<=4
    result={}
    for j,(l,h) in enumerate(windows):
        valid=v.all(1)&(truth[:,:l].amin(1)>4)
        hit=closest(truth)[:,j]<=4
        result[str(l)]=[int(mask.sum()) for mask in [valid&hit,valid&hit&~alarm[:,j],valid&~hit,valid&~hit&alarm[:,j]]]
    return result

def main():
    d=dataset('train')
    for k in ('scene','uid'):np.testing.assert_array_equal(np.load(out/'ids.npz')[k],d[k].cpu().numpy())
    for k in ('dims','points'):d[k]=torch.from_numpy(np.load(out/'cache.npz')[k]).cuda()
    ego=torch.from_numpy(np.load(dest/'ego.npy')).cuda()
    torch.testing.assert_close(ego[:,9::10],d['native'][:,0,9::10]-30*d['features'][:,0,22:38].reshape(-1,8,2),atol=.001,rtol=.0001)
    fit=((d['scene']%10!=0)&d['valid'].all(1)).nonzero().flatten()
    hold=(d['scene']%10==0).nonzero().flatten()
    teacher=predictor(True)
    mat=teacher.mat
    w=weights(d['valid'])
    def forward(pair,i,fast=False):
        return decode(*pair,d['features'][i],d['agent'][i],d['native'][i],mat,fast)
    @torch.no_grad()
    def report(pair):
        r=check(d,hold,pair,mat)
        pred,p,*_=forward(pair,hold,True)
        r['risk']=rates(pred[torch.arange(len(hold)),p.argmax(1)],d['gt'][hold],d['valid'][hold],ego[hold])
        return r
    with torch.no_grad():
        pair=teacher.net,teacher.motion
        b=report(pair)
        _,p,z,l,*_=forward(pair,slice(None),True)
        top=p.argmax(1)
        truth=separation(d['gt'],ego)
        clear=margin(d['gt'][:,None,4::5],d['dims'],d['points'][:,6:])>.15
    results={'A6':b,'selected':'A6'}
    best=0.
    print('A6',b,flush=True)
    for factor in (0.,.02,.08):
        net=predictor(True).net
        params=list(net.parameters())
        pair=net,teacher.motion.requires_grad_(False)
        opt=torch.optim.AdamW(params,lr=.00004,fused=True)
        torch.manual_seed(3407)
        for epoch in range(1,5):
            for i in fit[torch.randperm(len(fit),device='cuda')].split(2048):
                pred,_,u,s,*_=forward(pair,i)
                y=pred[torch.arange(len(i)),top[i]]
                cost=((pred-d['gt'][i,None]).norm(dim=-1)*w[i,None]).sum(-1)
                anchor=(u-z[i]).square().mean()+.1*(s-l[i]).square().mean()
                a=violations(pred)
                dyn=F.relu(a[:,:,:4]-.80).amax(-1).mean()+.06*F.relu(a[:,:,4]-1).mean()
                m=margin(pred[:,:,4::5],d['dims'][i],d['points'][i,:6])
                road=(F.relu(.1-m)*clear[i]).amax(-1).mean()
                loss=cost.amin(1).mean()+.25*cost.gather(1,top[i,None]).mean()+.5*anchor+.6*dyn+.8*road+factor*risk_loss(y,ego[i],truth[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,3.)
                opt.step()
            if epoch not in (2,4):continue
            name=f'{factor}_{epoch}'
            r=results[name]=report(pair)
            change=np.array(list(r['risk'].values()))-np.array(list(b['risk'].values()))
            value=score(r,b)
            print(name,r['risk'],value,flush=True)
            # Require fewer mid misses, no more late misses, no extra false alarms in aggregate.
            if change[0,1]<0 and change[1,1]<=0 and change[:,3].sum()<=0 and value>best:
                best=value
                results['selected']=name
                torch.save(dict(joint=net.state_dict(),motion=pair[1].state_dict(),mat=mat,name=name),dest/'candidate.pt')
    (dest/'hold.json').write_text(json.dumps(results,indent=2))
    print('choice',results['selected'])
if __name__=='__main__':main()
