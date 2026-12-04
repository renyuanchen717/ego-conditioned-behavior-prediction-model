import json, os
import torch
from ndp_mode_adapter.frozen_features import FrozenFeatures
from fused_attention import install

torch.manual_seed(3407)
model=FrozenFeatures(os.environ['NDPNET_CHECKPOINT'],'cuda').model
layers=[x for x in model.modules() if type(x).__name__=='AttentionLayer']
cases=[]
with torch.inference_mode():
    for i,layer in enumerate(layers):
        nn=17+i%7
        ne=[0,13,241,613][i%4]
        x=torch.randn(nn,layer.to_q.in_features,device='cuda')
        y=torch.randn(nn+2,layer.to_q.in_features,device='cuda')
        e=torch.stack([torch.randint(nn,(ne,),device='cuda'),torch.randint(nn,(ne,),device='cuda')])
        r=torch.randn(ne,x.size(1),device='cuda') if layer.has_pos_emb else None
        args=((x,y),r,e)
        cases.append((layer,args,layer(*args)))
    install(model)
    errors=[]
    for layer,args,ref in cases:
        new=layer(*args)
        torch.testing.assert_close(new,ref,rtol=2e-4,atol=3e-5)
        errors.append((new-ref).abs().max().item())
    print(json.dumps(dict(layers=len(errors),max_abs=max(errors),errors=errors)))
