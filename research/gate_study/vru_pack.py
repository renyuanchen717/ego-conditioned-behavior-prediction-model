"""Keep training VRUs only, preserving previous split."""
import torch
from independent import batches,out
dest=out/'vru_v1'
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    data={k:[] for k in ['scene','typ','features','agent','valid','reactor','gt','native','uid']}
    for d in batches('train',247):
        m=(d['typ']==2)|(d['typ']==3)
        for k in data:data[k].append(d[k][m])
    t={k:torch.cat(v) for k,v in data.items()}
    for typ in (2,3):
        for train in [True,False]:
            sel=(t['typ']==typ)&((t['scene']%10!=0)==train)
            print(typ,train,int(sel.sum()),int(t['reactor'][sel].sum()))
    torch.save(t,dest/'train.pt')
