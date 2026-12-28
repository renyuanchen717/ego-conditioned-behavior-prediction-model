"""A1 mode ranking and A2 eight-knot residual, sharing the same frozen ranker."""
import argparse
import json
import torch
from torch import nn
from torch.nn import functional as F
from audit import load,out
from independent import read,summary
from extract import errors

from online.head import ModeHead, interpolate

def cost(pred,gt,valid):
    d=(pred-gt[:,None]).norm(dim=-1)
    loss=0
    for a,b,w in [(0,30,.30),(30,50,.35),(50,80,.35)]:
        mask=valid[:,None,a:b]
        loss=loss+w*(d[:,:,a:b]*mask).sum(2)/mask.sum(2).clamp_min(1)
    return loss+.10*d[:,:,79]*valid[:,None,79]

def train(d,path):
    ids=(d['scene']%10!=0).nonzero().flatten()
    torch.manual_seed(3407)
    for role,width in [('rank',1),('offset',16)]:
        net=ModeHead(width).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
        for epoch in range(12):
            total=torch.zeros((),device='cuda')
            for b in ids[torch.randperm(len(ids),device='cuda')].split(4096):
                f=d['features'][b]
                z=net(f,d['agent'][b])
                y=d['gt'][b]; v=d['valid'][b]; n=d['native'][b]
                c=cost(n,y,v)
                if role=='rank':
                    logits=f[:,:,0]+z.squeeze(-1)
                    gap=(c[:,:,None]-c[:,None,:]).clamp_min(0)
                    loss=(gap*F.softplus(logits[:,:,None]-logits[:,None,:])).mean()
                else:
                    offset=interpolate(z)
                    # Native assignment preserves mode identity. Keep other modes near prior.
                    corrected=cost(n+offset,y,v)
                    win=c.argmin(1,keepdim=True)
                    loss=corrected.gather(1,win).mean()+.02*offset.abs().mean()+.02*z.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total+=loss.detach()*len(b)
            print(role,epoch+1,float(total/len(ids)),flush=True)
        torch.save(net.state_dict(),path/f'{role}.pt')

@torch.inference_mode()
def evaluate(v,path,gatepath):
    rank=ModeHead(1).cuda().eval()
    head=ModeHead(16).cuda().eval()
    rank.load_state_dict(load(path/'rank.pt'))
    head.load_state_dict(load(path/'offset.pt'))
    old=load(gatepath/'paired.pt')
    for k in ['scene','uid']:
        assert torch.equal(v[k].cpu(),old[k])
    probs=[]
    branches={'A1':[],'A2':[]}
    for i in torch.arange(len(v['uid']),device='cuda').split(4096):
        f=v['features'][i]; agent=v['agent'][i]; n=v['native'][i]
        logits=f[:,:,0]+rank(f,agent).squeeze(-1)
        prob=logits.softmax(1)
        probs.append(prob)
        refined=n+interpolate(head(f,agent))
        for name,pred in [('A1',n),('A2',refined)]:
            branches[name].append(errors(pred,prob,v['gt'][i],v['valid'][i]))
    result={}
    for name,rows in branches.items():
        e=torch.stack([v['err'][:,0],torch.cat(rows)],1)
        assert torch.isfinite(e).all()
        if name=='A1':
            torch.testing.assert_close(e[:,0,[2,3,6,7,10,11]],e[:,1,[2,3,6,7,10,11]])
        gates={k:old['gates'][k].cuda() for k in ['G0','G2','G4','G5','relation']}
        gates['all']=torch.ones_like(v['reactor'])
        result[name]=summary(dict(v,err=e),gates)
        torch.save(e.cpu(),path/f'{name}_errors.pt')
        for k in ['G2','G5','all']:
            a=result[name]['reactors'][k]
            print(name,k,*[round(a[j],5) for j in ['ADE3','ADE5','ADE8','FDE8','minADE8','minFDE8']])
    (path/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--blocks',type=int,default=247)
    n=ap.parse_args().blocks
    path=out/f'residual_{n}'
    path.mkdir(exist_ok=True)
    t,v=read(n,True)
    train(t,path)
    evaluate(v,path,out/f'independent_{n}')
