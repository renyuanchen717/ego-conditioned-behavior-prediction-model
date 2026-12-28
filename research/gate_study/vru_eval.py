"""Analyse fixed VRU projection. Verify that vehicle outputs cannot change."""
import torch,json
from joint_eval import validation
from vru import trained,Typed,dest,score,baselines,prep,subset,frozen
from joint_fast import Predictor

@torch.inference_mode()
def main():
    val=validation()
    typed=Typed().eval()
    rank,offset=frozen()
    motion=trained('motion')
    f,a=val['features'],val['agent']
    assert torch.equal(f[:,0,19:22].argmax(1)+1,val['typ'])
    z,l=typed(f,a)
    m=val['typ']==1
    for x,y in zip((z,l),typed.net(f,a)):assert torch.equal(x[m],y[m])
    r={}
    for typ in (2,3):
        mask=val['typ']==typ
        d=subset(val,mask)
        prep(typed.net,motion,d)
        rows=baselines(d,rank,offset)
        rows['typed']=score(d,z[mask],l[mask])
        rows['A2plus']=score(d,offset(d['features'],d['agent']).reshape(-1,6,8,2),d['features'][:,:,0]+rank(d['features'],d['agent']).squeeze(-1))
        r[typ]=rows
    (dest/'val.json').write_text(json.dumps(r,indent=2))
    for k,rr in r.items():
        for key,item in rr.items():
            x=item['reactor']
            print(k,key,*[round(x[j],4) for j in ('ADE3','ADE5','ADE8','FDE8','minADE8','minFDE8','covered','joint')])
if __name__=='__main__':main()
