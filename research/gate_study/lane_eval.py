"""Keep all vehicle reactors, including map misses. No test tuning."""
import json,torch
from lane_model import dataset,prep,LaneNet,dest,load,basis,expand,protected,shape
from extract import errors
from lane_tail import merge,refine,tail_weights
from joint import trained

@torch.inference_mode()
def evaluate():
    net=LaneNet().cuda().eval()
    net.load_state_dict(load(dest/'lane.pt'))
    d=dataset('val')
    b=prep(d)
    f=d['features']
    g,v=d['gt'],d['valid']
    p=b['p']
    mat=basis()
    full=v.all(1)
    truth=shape(g[:,None])
    old=(shape(b['y'])==truth).any(1)
    snapshots={}
    report={}
    def measure(name,y):
        e=errors(y,p,g,v)
        assert torch.isfinite(e).all()
        r={'n':len(v),'complete':int(full.sum())}
        for i,h in enumerate([30,50,80]):
            for j,k in enumerate(('ADE','FDE','minADE','minFDE')):
                ok=v[:,:h].any(1) if j%2==0 else v[:,h-1]
                r[k+str(h//10)]=float(e[ok,4*i+j].mean())
                e[~ok,4*i+j]=torch.nan
        for i,(l,h) in enumerate([(30,50),(50,80)]):
            ok=v[:,l:h].any(1)
            e[~ok,12+i]=torch.nan
            r[f'ADE{l//10}_{h//10}']=float(e[ok,12+i].mean())
        hit=shape(y)==truth
        close=(y-g[:,None]).norm(dim=-1)
        near=(close.mean(2)<=2)&(close[:,:,-1]<=4)
        flags=torch.stack((hit.any(1),near.any(1),(hit&near).any(1)),1)
        r.update(coverage=int((hit.any(1)&full).sum()),gained=int((hit.any(1)&~old&full).sum()),
                 lost=int((~hit.any(1)&old&full).sum()),good_gain=int(((hit&near).any(1)&~old&full).sum()),
                 geo=int((near.any(1)&full).sum()),joint=int(((hit&near).any(1)&full).sum()))
        snapshots[name]=(e.cpu(),flags.cpu())
        report[name]=r
        print(name,*[round(r[k],5) for k in ('ADE3','ADE5','ADE8','FDE8','minADE8','minFDE8','coverage','gained','lost','good_gain','geo','joint')],flush=True)
    y=b['y']
    measure('base',y)
    correction=expand(net.correct(f,b['prior']),mat)
    adjusted=y+correction
    measure('adjusted',adjusted)
    stable=(shape(y)==shape(adjusted))
    stable_y=torch.where(stable[:,:,None,None],adjusted,y)
    measure('stable',stable_y)
    ctrl,logit=net.generate(f,b['path'],b['x'])
    for threshold in [.03,.1,.25]:
        score=logit.masked_fill(~b['available']|(logit.sigmoid()<threshold),-torch.inf)
        for limit in [1.5,3.]:
            for k,base in [('stable',stable_y),('direct',y)]:
                pred,use=protected(base,p,ctrl,score,mat,limit)
                key=f'{k}_{threshold}_{limit}'
                measure(key,pred)
                report[key]['changes']=int(use.sum())
    late=refine(net,b,f,mat)
    measure('late',late)
    extra=expand(ctrl,mat)
    prior=trained('motion')(f,d['agent'])[1].softmax(1).gather(1,shape(extra))
    for src,confidence in [('map',logit.sigmoid()),('both',(logit.sigmoid()*prior).sqrt())]:
        for threshold in (.05,.1,.2):
            score=confidence.masked_fill(~b['available'],0)
            for lim in (2.,3.):
                pred,use=merge(late,p,ctrl,score,mat,lim,threshold,tail_weights(mat))
                assert torch.equal(y[:,:,:50],pred[:,:,:50])
                assert torch.equal(pred[~b['available'].any(1)&(d['length'].amax(1)==0)],y[d['length'].amax(1)==0])
                key=f'{src}_{threshold}_{lim}'
                measure(key,pred)
                report[key]['changes']=int(use.sum())
    for dist in (10,18):
        for threshold in (.01,.03,.05,.08):
            score=(logit.sigmoid()*prior).sqrt().masked_fill(~b['available'],0)
            pred,use=merge(late,p,ctrl,score,mat,3.,threshold,tail_weights(mat),4,dist)
            key=f'branch_{dist}_{threshold}'
            assert torch.equal(y[:,:,:50],pred[:,:,:50])
            measure(key,pred)
            report[key]['changes']=int(use.sum())
    torch.save(dict(scene=d['scene'].cpu(),uid=d['uid'].cpu(),full=full.cpu(),rows=snapshots),dest/'paired.pt')
    (dest/'val.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':evaluate()
