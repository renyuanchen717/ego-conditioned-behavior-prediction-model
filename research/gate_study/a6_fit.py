"""A6 pilot. A5-compatible decoder, training-only edge and dynamics constraints."""
from six_fit import decode,metrics,weights,torch,json,F,folder
from six_eval import models,basis
from lane_model import dataset
import numpy as np
out=folder.parent/'a6_v1'

def smooth_basis(alpha):
    # Smooth the linear interpolation matrix once. Preserve position at 0 and 8s.
    mat=basis()
    if not alpha:return mat
    t=torch.eye(81,device=mat.device,dtype=torch.float64)
    D=t.diff(n=2,dim=0)
    q=t+alpha*D.T@D
    y=F.pad(mat.double(),(1,0)).T
    mid=torch.linalg.solve(q[1:-1,1:-1],y[1:-1]-q[1:-1,-1:]*y[-1:])
    return torch.cat([mid,y[-1:]]).T.float().contiguous()

def violations(y):
    path=F.pad(y,(0,0,1,0))
    v=2*(path[:,:,5:]-path[:,:,:-5])
    accel=2*(v[:,:,5:]-v[:,:,:-5])
    mid=.5*(v[:,:,5:]+v[:,:,:-5])
    speed=mid.norm(dim=-1)
    lat=(mid[...,0]*accel[...,1]-mid[...,1]*accel[...,0]).abs()/speed.clamp_min(.01)
    lat=lat*(speed>=2)
    curvature=lat/speed.clamp_min(.01).square()*(speed>=3)
    raw=100*torch.diff(path,n=2,dim=2).norm(dim=-1)
    return torch.stack([v.norm(dim=-1).amax(2)/40,accel.norm(dim=-1).amax(2)/8,
                        lat.amax(2)/5,curvature.amax(2)*4,raw.amax(2)/8],-1)

def margin(y,dims,points):
    # Three discs. Use fixed teacher correspondences; exact polygon audit is separate.
    v=torch.diff(y,dim=2,prepend=torch.zeros_like(y[:,:,:1])).detach()
    h=torch.where(v.norm(dim=-1,keepdim=True)>=.25,F.normalize(v,dim=-1),v.new_tensor([1.,0.]))
    offset=h*((dims[:,0]-dims[:,1]).clamp_min(0)/2)[:,None,None,None]
    q=torch.stack([y-offset,y,y+offset],3)
    return (q-points).norm(dim=-1).amin(-1)-dims[:,1,None,None]/2

@torch.no_grad()
def check(d,ids,pair,mat):
    y,p,*_=decode(*pair,d['features'][ids],d['agent'][ids],d['native'][ids],mat,True)
    m=metrics(y,p,d['gt'][ids],d['valid'][ids]).double().nanmean(0)
    dyn=violations(y)
    risk=margin(y[:,:,4::5],d['dims'][ids],d['points'][ids,:6])
    ar=torch.arange(len(ids),device=p.device)
    keys=['ade3','ade5','ade8','fde8','min3','min5','min8','minfde','mid','tail','behavior','joint']
    r=dict(zip(keys,m[[0,4,8,9,2,6,10,11,12,13,14,16]].tolist()))
    for k,a in [('motion',dyn[:,:,:4].amax(2)>1),('spike',dyn[:,:,4]>1),('road',risk.amin(-1)<0)]:
        r[k]=float(a.any(1).float().mean())
        r[k+'_top']=float(a[ar,p.argmax(1)].float().mean())
    return r

def score(r,b):
    err=['ade3','ade5','mid','tail','ade8','fde8','min3','min5','min8','minfde']
    if max(r[k]/b[k] for k in err)>1.005 or min(r[k]-b[k] for k in ['behavior','joint'])<-.002:return -100.
    return sum(b[k]-r[k] for k in ('motion','road','motion_top','road_top'))+.05*(b['spike']-r['spike'])+sum(1-r[k]/b[k] for k in err)/5

def main():
    d=dataset('train')
    meta=np.load(out/'ids.npz')
    for k in ('scene','uid'):np.testing.assert_array_equal(meta[k],d[k].cpu().numpy())
    data=np.load(out/'cache.npz')
    for k in ('dims','points'):d[k]=torch.from_numpy(data[k]).cuda()
    complete=d['valid'].all(1)
    fit=((d['scene']%10!=0)&complete).nonzero().flatten()
    hold=(d['scene']%10==0).nonzero().flatten()
    base=models(True)
    w=weights(d['valid'])
    with torch.no_grad():
        y,p,z,l,c,h=decode(*base,d['features'],d['agent'],d['native'],basis(),True)
        ref=torch.from_numpy(np.load(out/'reference.npy')).cuda()
        torch.testing.assert_close(ref[:,:6],y[:,:,4::5])
        # No boundary penalty at times when the recorded target itself touches.
        clear=margin(ref[:,6:],d['dims'],d['points'][:,6:])>.15
        b=check(d,hold,base,basis())
    print('n',len(fit),len(hold),flush=True)
    report={'A5':b}
    best=-1e9
    def record(name,pair,mat):
        nonlocal best
        r=check(d,hold,pair,mat)
        value=score(r,b)
        report[name]=r
        print(name,round(value,6),*[round(r[k],5) for k in ('mid','ade8','min8','joint','motion','road','spike','motion_top','road_top')],flush=True)
        if value>best:
            best=value
            report['selected']=name
            torch.save(dict(joint=pair[0].state_dict(),motion=pair[1].state_dict(),mat=mat,name=name),out/'candidate.pt')
        (out/'hold.json').write_text(json.dumps(report,indent=2))
    record('A5',base,basis())
    for a in (1,8,32):record('smooth'+str(a),base,smooth_basis(a))
    for role,kine,edge in [('control',0,0),('physics',.6,0),('combined',.6,.8),('strong',1.5,2.)]:
        torch.manual_seed(3407)
        pair=models(True)
        params=list(pair[0].parameters())+list(pair[1].parameters())
        opt=torch.optim.AdamW(params,lr=.00016,fused=True)
        mat=smooth_basis(8)
        for epoch in range(1,9):
            if epoch==6:opt.param_groups[0]['lr']*=.25
            for i in fit[torch.randperm(len(fit),device='cuda')].split(2048):
                pred,prob,u,s,ctrl,logit=decode(*pair,d['features'][i],d['agent'][i],d['native'][i],mat)
                cost=((pred-d['gt'][i,None]).norm(dim=-1)*w[i,None]).sum(-1)
                top=p[i].argmax(1,keepdim=True)
                fit_loss=cost.amin(1).mean()+.25*cost.gather(1,top).mean()
                anchor=(u-z[i]).square().mean()+.08*(ctrl-c[i]).square().mean()+.1*(s-l[i]).square().mean()+.08*(logit-h[i]).square().mean()
                a=violations(pred)
                dyn=F.relu(a[:,:,:4]-.80).amax(-1).mean()+.06*F.relu(a[:,:,4]-1).mean()
                r=margin(pred[:,:,4::5],d['dims'][i],d['points'][i,:6])
                road=(F.relu(.1-r)*clear[i]).amax(-1).mean()
                loss=fit_loss+.25*anchor+kine*dyn+edge*road
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,3.)
                opt.step()
            if epoch in [2,5,8]:record(role+str(epoch),pair,mat)
    print('choice',report['selected'],flush=True)
if __name__=='__main__':main()
