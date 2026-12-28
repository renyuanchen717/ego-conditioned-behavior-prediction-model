"""Per-agent factual proximity scores. Inputs are predictions and candidate plans only."""
import torch

WINDOWS={'mid':(30,50),'late':(50,80)}

def features(dist,p,lo,hi):
    # dist [...,6,80], probabilities [...,6]. No GT or event eligibility at inference.
    j=p.argmax(-1,keepdim=True)
    def top(x):return x.gather(-1,j).squeeze(-1)
    def avg(x):return (x*p).sum(-1)
    d=dist[...,lo:hi]
    gap=d.amin(-1)
    pre=dist[...,:lo].amin(-1)
    # Smooth proximity around 4m, for minimum distance and duration.
    soft=((4-gap)*2).sigmoid()
    before=((4-pre)*2).sigmoid()
    duration=((4-d)*2).sigmoid().mean(-1)
    direct=torch.stack([top(gap).clamp_max(15),top(soft),top(duration),
                        top(pre).clamp_max(12),top(before),top(d[...,0]).clamp_max(18),
                        top(d[...,-1]).clamp_max(18)],-1)
    extra=torch.stack([avg(soft),avg(duration),avg(before),avg(soft*(1-before)),
                       avg(gap.clamp_max(15)),gap.amin(-1).clamp_max(15),
                       soft.mean(-1),duration.mean(-1),p.amax(-1),
                       avg(soft.square())-avg(soft).square()],-1)
    return direct,torch.cat([direct,extra],-1)

def predict(x,params):
    return (x@params[:-1]+params[-1]).sigmoid()

class RiskScore:
    """Return two separate per-target scores without modifying planning decisions."""
    def __init__(self,config,model,device='cuda',kind='multi'):
        self.params=[torch.tensor(config[w][model][kind]['params'],dtype=torch.float32,device=device) for w in WINDOWS]
        self.col={'top_cal':0,'multi':1}[kind]
    def __call__(self,paths,p,ego):
        assert paths.shape[-3:]==(6,80,2) and paths.shape[:-2]==p.shape
        assert ego.shape==paths.shape[:-3]+(80,2)
        dist=(paths-ego.unsqueeze(-3)).norm(dim=-1)
        return torch.stack([predict(features(dist,p,*win)[self.col],par)
                            for win,par in zip(WINDOWS.values(),self.params)],-1)
