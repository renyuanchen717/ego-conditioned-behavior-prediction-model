import os,json
from pathlib import Path
import numpy as np
from fast_relation import FastRelation
from m2i_live import utils

class LocalRouter:
    def __init__(self,checkpoint,*args):
        base=Path(os.environ['LOCAL_M2I'])
        self.models={}
        for typ,name in enumerate(['pair_vv','pair_vp','pair_vc'],1):
            model=FastRelation(checkpoint if typ==1 else base/name/'best.pt',*args)
            model.args.other_params=[name if k=='pair_vv' else k for k in model.args.other_params]
            model.target_type=typ
            self.models[typ]=model
        self.checkpoint_hash={k:m.checkpoint_hash for k,m in self.models.items()}
        self.out=Path(os.environ['VE_OUTPUT'])
        (self.out/'relations.json').write_text(json.dumps(self.checkpoint_hash))
        utils.args=self.models[1].args

    def predict(self,ctx,target_ids,api,ego,origin):
        ids=ctx['metadata']['ordered_track_ids']
        types=ctx['data']['agent'].type.numpy()
        kinds=np.array([types[ids.index(t)] for t in target_ids])
        result=None
        counts={}
        for typ,model in self.models.items():
            idx=np.flatnonzero(kinds==typ)
            if typ!=1 and not len(idx):continue
            utils.args=model.args
            try:
                part=model.predict(ctx,target_ids if typ==1 else [target_ids[i] for i in idx],api,ego,origin)
            finally:
                utils.args=self.models[1].args
            if typ==1:
                result=part
            else:
                for key in ('classes','probability','ego_influencer','unsupported_fallback'):
                    result[key][idx]=part[key]
            counts[typ]=[len(idx),int((result['classes'][idx]>=0).sum()),int(result['ego_influencer'][idx].sum())]
        with (self.out/'routing.jsonl').open('a') as stream:
            print(json.dumps(counts),file=stream)
        return result
