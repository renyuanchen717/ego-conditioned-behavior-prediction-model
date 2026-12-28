"""Paired scene bootstrap, resampling predictions with gates fixed."""
import argparse
import json
import torch
from audit import load,out

def compare(n):
    path=out/f'pilot_{n}'
    evaluate(path, [('G5','G2'),('G6','G5')])

def evaluate(path, pairs):
    d=load(path/'paired.pt')
    result={}
    torch.manual_seed(3407)
    for name,m in [('all',torch.ones_like(d['reactor'])),('reactors',d['reactor']),
                   ('background',~d['reactor']),('late_proxy',d['late'])]:
        v=d['valid'][m]
        valid=torch.stack([v[:,:30].any(1),v[:,:50].any(1),v.any(1),v[:,79],
                           v[:,50:].any(1),v.any(1),v[:,79]],1)
        delta=(d['err'][m,1]-d['err'][m,0])[:,[0,4,8,9,13,10,11]]*valid
        keys=['ADE3','ADE5','ADE8','FDE8','ADE5_8','minADE8','minFDE8']
        diff=[(d['gates'][a][m].float()-d['gates'][b][m].float())[:,None]*delta
              for a,b in pairs]
        scenes,ids=d['scene'][m].unique(return_inverse=True)
        mat=torch.cat([valid.float(),*diff],1).double().cuda()
        sums=mat.new_zeros(len(scenes),mat.shape[1]).index_add_(0,ids.cuda(),mat)
        draws=[]
        for _ in range(40):
            idx=torch.randint(len(scenes),(50,len(scenes)),device='cuda')
            counts=torch.zeros_like(idx,dtype=torch.double).scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.double))
            den,*num=(counts@sums).split(len(keys),1)
            draws.append(torch.stack([x/den for x in num],1))
        q=torch.cat(draws).quantile(mat.new_tensor([.025,.975]),dim=0).cpu()
        result[name]={label:{key:[float(x) for x in q[:,i,j]] for j,key in enumerate(keys)}
                      for i,label in enumerate(a+'-'+b for a,b in pairs)}
    (path/'intervals.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--blocks',type=int,default=31)
    compare(parser.parse_args().blocks)
