"""Measure additional coverage without replacing any existing mode."""
import torch,json
from lane_model import dataset,prep,LaneNet,dest,load,basis,expand,shape

@torch.inference_mode()
def main():
    d=dataset('val')
    b=prep(d)
    net=LaneNet().cuda().eval()
    net.load_state_dict(load(dest/'lane.pt'))
    ctrl,logit=net.generate(d['features'],b['path'],b['x'])
    extra=expand(ctrl,basis())
    full=d['valid'].all(1)
    g=d['gt']
    truth=shape(g[:,None])
    def hits(y):
        hit=shape(y)==truth
        dist=(y-g[:,None]).norm(dim=-1)
        geo=(dist.mean(-1)<=2)&(dist[:,:,-1]<=4)
        return torch.stack((hit,geo,hit&geo),2)
    old=hits(b['y']).any(1)
    new=hits(extra)
    novel=(shape(extra)[:,:,None]!=shape(b['y'])[:,None,:]).all(2)
    out=dict(full=int(full.sum()),base=old[full].sum(0).tolist())
    for name,eligible in [('all',b['available']),('novel',b['available']&novel),
                          ('novel03',b['available']&novel&(logit.sigmoid()>=.03))]:
        best=logit.masked_fill(~eligible,-torch.inf).argmax(1,keepdim=True)
        single=eligible&torch.zeros_like(eligible).scatter_(1,best,True)
        for k,use in [('pool',eligible),('one',single)]:
            flags=(new&use[:,:,None]).any(1)
            out[name+'_'+k]=dict(targets=int(use[full].any(1).sum()),added=int(use[full].sum()),
                gains=(flags[full]&~old[full]).sum(0).tolist(),
                close_recovery=int((flags[:,2]&~old[:,0]&full).sum()))
    print(out)
    (dest/'aux.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
