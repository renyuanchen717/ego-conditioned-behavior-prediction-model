import json
from pathlib import Path
import torch
from torch import nn
from rank_features import BASE_DIM

OUT=Path(__file__).resolve().parent

class Ranker(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(dim,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.score=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        h=self.encode(x)
        return x[:,:,0]+self.score(torch.cat([h,h.mean(1,keepdim=True).expand_as(h)],-1)).squeeze(-1)

def train():
    blocks=[torch.load(p,weights_only=True) for p in sorted((OUT/'train_features').glob('*.pt'))]
    x,y,hold=[torch.cat(k).cuda() for k in zip(*blocks)]
    del blocks
    assert torch.isfinite(x).all() and torch.isfinite(y).all() and x.shape[-1]==54
    train_ids=(~hold).nonzero().flatten()
    for name in ('control','plan'):
        torch.manual_seed(3407)
        data=x.clone()
        if name=='control':data[:,:,BASE_DIM:]=0
        model=Ranker(x.shape[-1]).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        best=float('inf'); hist=[]
        for epoch in range(1,21):
            model.train()
            for idx in train_ids[torch.randperm(len(train_ids),device='cuda')].split(1024):
                logits=model(data[idx])
                errors=y[idx]
                # Weight pairwise preferences by the ADE cost of choosing the worse mode.
                gap=errors[:,:,None]-errors[:,None,:]
                penalty=torch.nn.functional.softplus(logits[:,:,None]-logits[:,None,:])
                loss=(gap.clamp_min(0)*penalty).mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            model.eval()
            with torch.no_grad():
                ids=hold.nonzero().flatten()
                losses=[y[i].gather(1,model(data[i]).argmax(-1,keepdim=True)) for i in ids.split(1024)]
                ade=torch.cat(losses).mean().item()
            hist.append(ade)
            if ade<best:
                best=ade;torch.save(dict(model=model.state_dict(),epoch=epoch),OUT/(name+'.pt'))
        print(name, 'train',len(train_ids),'holdout',int(hold.sum()), 'best',best,'epoch',hist.index(best)+1,flush=True)
        (OUT/(name+'_fit.json')).write_text(json.dumps(dict(train=len(train_ids),holdout=int(hold.sum()),holdout_ADE=hist)))
if __name__=='__main__':train()
