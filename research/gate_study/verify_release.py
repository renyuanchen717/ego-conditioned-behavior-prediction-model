"""Compare the shipped PyTorch implementation with frozen research decoders."""
import torch
from predict import Forecast
from a6_eval import predictor
from audit import load,root
from novel import frozen
from online.head import interpolate
from rank_features import feature_matrix

@torch.inference_mode()
def main():
    models=[Forecast(k).cuda() for k in ('A2_all','A6')]
    old=predictor(True)
    rank,offset=frozen()
    for sid in ['a607bb38ed93b888','79f60bd07f4c9ef4','4680e1fb10c57daa']:
        raw=load(root/'features'/sid[:2]/(sid+'.pt'))
        ix=raw['native_valid']&(raw['types']>=1)&(raw['types']<=3)
        x={k:raw[k][ix].cuda() for k in ('native','native_prob','agent_features','origin','yaw','types')}
        x['ego_current']=raw['ego_current'].cuda()
        plans=raw['ego_plan'].cuda()[None]+torch.linspace(0,2,8,device='cuda')[:,None,None]*torch.linspace(0,1,80,device='cuda')[None,:,None]
        a=len(x['native'])
        def repeat(k):return x[k][None].expand(len(plans),*x[k].shape).flatten(0,1)
        features=feature_matrix(*(repeat(k) for k in ('native','native_prob','origin','yaw','types')),
                                x['ego_current'].expand(len(plans)*a,-1),
                                plans[:,None].expand(-1,a,-1,-1).flatten(0,1))
        agent=repeat('agent_features')
        y=repeat('native')+interpolate(offset(features,agent))
        q=(features[:,:,0]+rank(features,agent).squeeze(-1)).softmax(1)
        for model,(paths,probs) in zip(models,[(y.reshape(8,a,6,80,2),q.reshape(8,a,6)),old(x,x['ego_current'],plans)]):
            new,p=model(x,plans)
            print(model.version,a,(paths-new).abs().max().item(),(probs-p).abs().max().item(),flush=True)
            torch.testing.assert_close(paths,new,atol=5e-5,rtol=1e-4)
            torch.testing.assert_close(probs,p,atol=5e-6,rtol=1e-4)
if __name__=='__main__':main()
