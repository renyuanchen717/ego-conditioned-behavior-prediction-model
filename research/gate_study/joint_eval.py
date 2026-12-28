"""Validation only. Compare top-1, six-mode precision and recovery under fixed budgets."""
import json,torch
from joint import trained,dest,expand,basis
from novel import frozen
from novel_eval import shape,protected
from study import data
from independent import join,batches

def validation():
    d=data(31)
    blocks=list(batches('val',31))
    join(d,{k:torch.cat([b[k] for b in blocks]).cuda() for k in blocks[0]})
    return d

@torch.inference_mode()
def main():
    d=validation()
    f,a=d['features'],d['agent']
    g,v=d['gt'],d['valid']
    mat=basis()
    rank,offset=frozen()
    base=d['native']+expand(offset(f,a).reshape(-1,6,8,2),mat)
    bp=(f[:,:,0]+rank(f,a).squeeze(-1)).softmax(1)
    ctrl,score=trained('motion')(f,a)
    truth=shape(g[:,None])
    ref=(shape(base)==truth).any(1)
    report={}
    ar=torch.arange(len(g),device='cuda')
    def measure(name,y,p):
        assert y.shape==base.shape and torch.isfinite(y).all()
        top=p.argmax(1)
        err=(y-g[:,None]).norm(dim=-1)
        match=shape(y)==truth
        hit=match.any(1)
        near=(err.mean(-1)<=2)&(err[:,:,-1]<=4)
        stats={}
        cols=[]
        for h in (30,50,80):
            mask=v[:,:h]
            ade=(err[:,:,:h]*mask[:,None]).sum(-1)/mask.sum(1,keepdim=True).clamp_min(1)
            for label,dist,ok in [('ADE',ade,mask.any(1)),('FDE',err[:,:,h-1],mask[:,-1])]:
                cols.append((label+str(h//10),dist[ar,top],ok))
                cols.append(('min'+label+str(h//10),dist.amin(1),ok))
        for lo,hi in [(30,50),(50,80)]:
            m=v[:,lo:hi]
            cols.append((f'ADE{lo//10}_{hi//10}',(err[ar,top,lo:hi]*m).sum(1)/m.sum(1).clamp_min(1),m.any(1)))
        for group,idx in [('reactor',d['reactor']),('bg',~d['reactor'])]:
            full=idx&v.all(1)
            r={label:float(value[ok&idx].mean()) for label,value,ok in cols}
            r.update(n=int(idx.sum()),full=int(full.sum()),covered=int((full&hit).sum()),
                     recovered=int((full&hit&~ref).sum()),lost=int((full&~hit&ref).sum()),
                     recovered_close=int((full&~ref&(match&near).any(1)).sum()),
                     joint=int((full&(match&near).any(1)).sum()),geo=int((full&near.any(1)).sum()))
            stats[group]=r
        report[name]=stats
        r=stats['reactor']
        print(name,*[round(r[k],5) for k in ('ADE3','ADE5','ADE8','FDE8','minADE8','minFDE8','covered','recovered','lost','recovered_close','joint','geo')],flush=True)
    for role in ['A2','joint','diversity']:
        if role=='A2':y,p=base,bp
        else:
            z,l=trained(role)(f,a)
            y,p=d['native']+expand(z,mat),l.softmax(1)
        measure(role,y,p)
        for lim in (1.,1.5,2.,3.):
            changed,use=protected(y,p,ctrl,score,mat,lim)
            assert torch.equal(changed[ar,p.argmax(1)],y[ar,p.argmax(1)])
            name=role+'_'+str(lim)
            measure(name,changed,p)
            report[name]['active']=int(use[d['reactor']].sum())
        if role=="joint":
            for lim in (2.,3.,5.):
                for cut in (.01,.03,.08):
                    lp=score.log_softmax(1)
                    masked=lp.masked_fill(lp.exp()<cut,-torch.inf)
                    changed,use=protected(y,p,ctrl,masked,mat,lim)
                    name=f"gate_{lim}_{cut}"
                    measure(name,changed,p)
                    report[name]["active"]=int(use[d["reactor"]].sum())
    (dest/'val.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
