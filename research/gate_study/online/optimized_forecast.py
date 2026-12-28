"""A2_all forecast adapter for the dedicated research launcher."""
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from ego_inputs import build_inputs
from head import ModeHead, interpolate
from rank_features import feature_matrix

class BatchedForecast:
    def __init__(self,batch_size,verify=False):
        config=json.loads(Path(os.environ['RESEARCH_CONFIG']).read_text())
        assert config['name']=='all576_a2_all' and not config['fast_relation']
        self.batch_size=batch_size  # keep original memo keys including short tail
        self.chunk=config['a2_chunk']
        self.memo=None
        self.check=os.getenv('AUDIT')=='1'
        self.path=Path(os.environ['VE_OUTPUT'])
        self.calls=0
        self.rank=ModeHead(1)
        self.offset=ModeHead(16)
        hashes={}
        for name,net in [('rank',self.rank),('offset',self.offset)]:
            p=Path(os.environ['A2_WEIGHTS'])/(name+'.pt')
            hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
            net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
            net.cuda().eval().requires_grad_(False)
        self.basis=torch.nn.functional.interpolate(
            torch.nn.functional.pad(torch.eye(8)[:,None],(1,0)),size=81,
            mode='linear',align_corners=True)[:,0,1:].contiguous().cuda()
        (self.path/'relations.json').write_text(json.dumps(dict(method='A2_all',m2i=False,weights=hashes)))

    def prepare(self,f,ctx,target_ids,api,ego,origin):
        # Legacy "reactors" field records the IDs sent to the conditional head.
        self.last={'reactors':list(target_ids)}

    @torch.inference_mode()
    def predict(self,f,plans,ctx,target_ids):
        start=time.perf_counter()
        assert plans.shape[1:]==(80,3) and torch.isfinite(plans).all()
        x,kept=build_inputs(f,ctx,plans[0])
        idx=[kept.index(t) for t in target_ids]
        a=len(idx)
        assert x['native_valid'][idx].all()
        keys=('native','native_prob','origin','yaw','types','agent_features')
        v={k:x[k][idx].cuda() for k in keys}
        current=x['ego_current'].cuda()
        xy=plans[:,:,:2].contiguous().cuda()
        if self.memo is not None:
            take,inv=self.memo
            unique=xy[torch.as_tensor(take,device='cuda')]
            inverse=torch.as_tensor(inv,device='cuda')
            assert torch.equal(unique[inverse],xy)
        else:
            unique=xy
            inverse=torch.arange(len(xy),device='cuda')

        def decode(block,reference=False):
            b=len(block)
            def expanded(k):
                return v[k][None].expand(b,*v[k].shape).flatten(0,1)
            n=expanded('native')
            feats=feature_matrix(n,expanded('native_prob'),expanded('origin'),expanded('yaw'),
                                 expanded('types'),current.expand(b*a,-1),
                                 block[:,None].expand(-1,a,-1,-1).flatten(0,1))
            z=expanded('agent_features')
            pick=(feats[:,:,0]+self.rank(feats,z).squeeze(-1)).softmax(1).argmax(1)
            ctrl=self.offset(feats,z)
            rows=torch.arange(b*a,device='cuda')
            if reference:
                y=(n+interpolate(ctrl))[rows,pick]
            else:
                points=ctrl[rows,pick].reshape(-1,8,2)
                y=n[rows,pick]+(points.transpose(1,2).contiguous()@self.basis).transpose(1,2)
            return y.reshape(b,a,80,2),pick.reshape(b,a)

        width=self.chunk
        while True:
            try:
                parts=[decode(chunk) for chunk in unique.split(width)]
                top,pick=[torch.cat(items) for items in zip(*parts)]
                break
            except torch.cuda.OutOfMemoryError:
                if width<=1:raise
                self.retries+=1
                width//=2
        self.actual_batch=width
        if self.check and not self.calls:
            y,m=[torch.cat(items) for items in zip(*(decode(c,True) for c in xy.split(16)))]
            assert torch.equal(m,pick[inverse])
            diff=(y-top[inverse]).abs().max().item()
            assert diff<.0002,diff
            (self.path/'a2_audit.json').write_text(json.dumps(dict(rows=len(xy),compact=len(unique),
                targets=a,max_error=diff,same_modes=True)))
        self.calls+=1
        assert torch.isfinite(top).all()
        result=top[inverse].cpu().numpy()
        choices=pick[inverse].cpu().tolist()
        self.seconds=time.perf_counter()-start
        return result,choices
