"""Check online gate + trajectory calculation against the offline target table."""
import sys
from collections import Counter
import torch
from parallel import Predictor
from audit import load,root,out
from extract import errors

@torch.inference_mode()
def run(n):
    net=Predictor(out/f'residual_{n}',out/f'independent_{n}').eval()
    sample=load(out/'val/000.pt')
    d=load(out/f'independent_{n}/paired.pt')
    err=load(out/f'residual_{n}/A2_errors.pt')
    count=0
    for s in list(Counter(sample['scene']))[:25]:
        x=load(root/'features'/s[:2]/(s+'.pt'))
        idx=x['native_valid'].nonzero().flatten()
        plan=x['ego_plan'][None]
        empty=net(x,plan,idx[:0])
        assert empty[0].shape==(1,0,6,80,2)
        y,p,g=net(x,plan,idx)
        sel=(d['scene']==int(s,16)%(2**63-1)).nonzero().flatten()
        cols=[idx.tolist().index(x['agent_ids'].index(int(d['uid'][i]))) for i in sel]
        assert torch.equal(g[0,cols],d['gates']['G5'][sel])
        e=errors(y[0,cols],p[0,cols],x['gt'][idx[cols]],x['future_valid'][idx[cols]])
        torch.testing.assert_close(e,err[sel,g[0,cols].long()],atol=2e-5,rtol=1e-4)
        count+=len(cols)
    print('full gate + residual replay correct',count)

if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 247)
