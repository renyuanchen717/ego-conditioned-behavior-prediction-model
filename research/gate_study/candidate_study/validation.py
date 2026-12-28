import os,sys,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from rank_features import feature_matrix

OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE/'test_m2i_vp_vc'))
from evaluate_checkpoints import mixed_gates, TestDataset, assemble, model_inputs, targets, ERD6

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    gates,_,_=mixed_gates('val',OUT)
    models={}
    for ep,name in [(30,'best.pt'),(36,'last.pt')]:
        state=torch.load(BASE/f'run_{ep}epochs'/name,weights_only=True,map_location='cpu')
        expected=json.loads((BASE/f'run_{ep}epochs'/f'val_{ep}.json').read_text())
        assert state['steps']==expected['optimizer_steps']
        model=ERD6(dict(state['config'],use_plan=True)).cuda().eval()
        model.load_state_dict(state['model'])
        models[ep]=model
    dest=OUT/'val_predictions'
    dest.mkdir(exist_ok=True)
    buf=[]; scene_count=0; chunk=0
    def save():
        nonlocal chunk
        torch.save({k:torch.cat([r[k] for r in buf]) if torch.is_tensor(buf[0][k])
                    else sum((r[k] for r in buf),[]) for k in buf[0]},dest/f'{chunk:03}.pt')
        buf.clear();chunk+=1
    for batch in DataLoader(TestDataset(gates,'val'),batch_size=4,num_workers=4,collate_fn=assemble):
        if batch is None: continue
        x=model_inputs(batch,'cuda'); y=targets(batch,'cuda')
        mask=y['reactor_mask']&y['future_valid'].any(-1)
        b,a=mask.nonzero(as_tuple=True)
        r={'scene':[batch['scene_id'][i] for i in b.tolist()],
           'id':[int(batch['agent_ids'][i][j]) for i,j in zip(b.tolist(),a.tolist())],
           'gate':batch['learned_gate'][mask.cpu()], 'type':x['types'][mask],
           'gt':y['gt'][mask],'valid':y['future_valid'][mask],
           'n':x['native'][mask],'pn':x['native_prob'][mask]}
        r['features']=feature_matrix(r['n'],r['pn'],x['origin'][mask],x['yaw'][mask],r['type'],x['ego_current'][b],x['ego_plan'][b])
        for ep,m in models.items():
            pred=m(x);r[str(ep)]=pred['new'][mask];r['p'+str(ep)]=pred['probability'][mask]
        buf.append({k:v.cpu() if torch.is_tensor(v) else v for k,v in r.items()})
        scene_count+=len(batch['scene_id'])
        if len(buf)==200:save()
    if buf:save()
    print('validation complete',scene_count,chunk,flush=True)
if __name__=='__main__':run()
