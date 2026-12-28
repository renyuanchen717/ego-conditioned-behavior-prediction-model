"""Matched candidate replay before safety overrides. Never alter the actual driving score."""
import numpy as np
import torch,json,sys
from pathlib import Path
from box_cases import work
from box_geometry import risks
from joint_fast import Predictor
from six_eval import models,folder
from risk_score import RiskScore
from interaction_k12.frames import to_local

def compare(d,values):
    inv=d['inverse'].numpy()
    scores=d['scores'].numpy()
    plans=d['plans'].numpy()
    base=d['baseline']
    assert scores.max()<=0 or scores.argmax()==base
    def delta(i,j,t):
        return float(np.linalg.norm(plans[inv[i],:t,:2]-plans[inv[j],:t,:2],axis=1).max())
    row=dict(step=d['step'],compact=len(plans),targets=len(d['ids']),before=base,
             score=float(scores[base]),positive=int((scores>0).sum()),arms={})
    for name,compact in values.items():
        r=compact[inv].astype(float)
        assert np.isfinite(r).all() and r.min()>=0 and r.max()<1.00001
        windows=[('both',[.05,.025]),('mid',[.05,0]),('late',[0,.025])]
        if name in ('A4_box','A5_box'):windows.append(('guard',[.05,.025]))
        for window,weights in windows:
            penalty=r@weights
            adjusted=scores*(1-penalty)
            assert np.array_equal(adjusted>0,scores>0)
            ix=int(adjusted.argmax()) if scores.max()>0 else base
            if window=='guard':
                # Exploratory filter on re-ranking, never a veto on original candidates.
                allowed=(r<=r[base]+.05).all(1)
                if scores.max()>0:ix=int(np.where(allowed,adjusted,-np.inf).argmax())
                if adjusted[ix]-adjusted[base]<.001 or delta(ix,base,50)<.5:ix=base
                assert allowed[ix]
            diff=delta(ix,base,50)
            row['arms'][name+'_'+window]=dict(index=ix,d3=delta(ix,base,30),d5=diff,d8=delta(ix,base,80),
                material=bool(diff>=.5 and adjusted[ix]-adjusted[base]>=.001),
                before=r[base].tolist(),after=r[ix].tolist(),
                score_drop=float(scores[base]-scores[ix]),advantage=float(adjusted[ix]-adjusted[base]))
    for name in ['box','center','cal','top_cal','box_top']:
        i,j=[row['arms'][m+'_'+name+'_both']['index'] for m in ['A4','A5']]
        row[name+'_model_gap']=delta(i,j,50)
    for name in ['A4','A5']:
        row[name+'_geometry_gap']=delta(*[row['arms'][name+'_'+k+'_both']['index'] for k in ['center','box']],50)
    return row

@torch.inference_mode()
def main(run):
    src=work/run
    config=json.loads((folder/'risk_v1/frozen.json').read_text())
    pairs={}
    for model in ['A4','A5']:
        net=Predictor(3.,.08)
        net.net,net.motion=models(model=='A5')
        pairs[model]=net,RiskScore(config,model),RiskScore(config,model,kind='top_cal')
    report={}
    for flag in sorted(src.glob('*/*/prefix.ok')):
        path=flag.parent
        steps=list(map(json.loads,(path/'steps.jsonl').open()))
        assert len(steps)==int(flag.read_text())==20
        rows=[]
        for file in sorted(path.glob('box_*.pt')):
            d=torch.load(file,map_location='cpu',weights_only=True)
            x={k:v.cuda() for k,v in d['x'].items()}
            cur=d['current'].cuda()
            plan=d['plans'].cuda()
            sizes=d['sizes'].float().cuda()
            assert (sizes>0).all()
            local=to_local(plan[:,None,:,:2],x['origin'][None,:,None],x['yaw'][None,:,None])
            yaw=plan[:,None,:,2]-x['yaw'][None,:,None]
            ego=torch.cat([local,yaw[...,None]],-1)
            vals={}
            for name,(net,cal,tc) in pairs.items():
                y,p=net(x,cur,plan[:,:,:2].contiguous())
                if name=='A4':
                    top=y.gather(2,p.argmax(-1)[:,:,None,None,None].expand(-1,-1,1,80,2)).squeeze(2)
                    torch.testing.assert_close(top,d['top'].cuda(),atol=5e-5,rtol=1e-4)
                v=risks(ego,y,p,sizes,d['ego_size'])
                v['cal']=cal(y,p,local).amax(1)
                v['top_cal']=tc(y,p,local).amax(1)
                vals.update({name+'_'+k:z.cpu().numpy() for k,z in v.items()})
            row=compare(d,vals)
            row['final']=steps[d['step']]['selected']
            rows.append(row)
        assert [r['step'] for r in rows]==[s['iteration'] for s in steps if s['targets']]
        report[path.name]=rows
        print(path.name,len(rows),sum(r['positive']>0 for r in rows),flush=True)
    assert len(report)==6
    (src/'box_replay.json').write_text(json.dumps(report,allow_nan=False))
if __name__=='__main__':main(sys.argv[1])
