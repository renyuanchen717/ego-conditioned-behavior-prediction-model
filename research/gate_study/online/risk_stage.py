"""Build a private overlay for each risk arm. Fail on unexpected source changes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
parent=here.parents[1]
base=parent/'ve_hybrid_all576'

def edit(path,before,after):
    s=path.read_text()
    assert s.count(before)==1,(path,before)
    path.write_text(s.replace(before,after))

def stage(folder,arm,weight):
    assert arm in ('P2','P3') and 0<=weight<1
    folder.mkdir(exist_ok=True,parents=True)
    for name in ['launch.py','run.py','all_planner.py']:
        shutil.copy(base/name,folder/name)
    shutil.copy(parent/'research_planner.py',folder)
    shutil.copy(here/'late.py',folder)
    calibration=json.loads((Path(os.environ['A2_WEIGHTS'])/'late_calibration.json').read_text())
    cfg=json.loads((here/'a2.json' if arm=='P3' else base/'configs/all576.json').read_text())
    cfg.update(risk_arm=arm,late_weight=weight,temperature=calibration[arm]['selected']['temperature'])
    config=folder/'experiment.json'
    if config.exists():assert json.loads(config.read_text())==cfg
    config.write_text(json.dumps(cfg,indent=2))
    opt=folder/'optimized_forecast.py'
    if arm=='P3':
        shutil.copy(here/'optimized_forecast.py',opt)
        subprocess.run(['patch','--batch','-d',str(folder),'-p0','-i',str(here/'compact.patch')],check=True)
        edit(opt,'def decode(block,reference=False):','def decode(block,reference=False,idx=None):')
        edit(opt,"pick=(feats[:,:,0]+self.rank(feats,z).squeeze(-1)).softmax(1).argmax(1)",
             """prob=(feats[:,:,0]+self.rank(feats,z).squeeze(-1)).softmax(1)
            pick=prob.argmax(1)""")
        edit(opt,'            return y.reshape(b,a,80,2),pick.reshape(b,a)',"""            if idx is not None:
                full=n+interpolate(ctrl)
                self.late.add(idx,full.reshape(b,a,6,80,2),prob.view(b,a,6))
            return y.reshape(b,a,80,2),pick.reshape(b,a)""")
        edit(opt,'parts=[decode(chunk) for chunk in unique.split(width)]',
             'parts=[decode(block,idx=idx) for block,idx in zip(unique.split(width),self.late.take.split(width))]')
    else:
        shutil.copy(parent/'optimized_forecast.py',opt)
        edit(opt,'        if gate.any():',"""        native_p=f['log_w'].to('cuda').index_select(0,index).softmax(-1)
        if not gate.any():
            for ix in self.late.take.split(32):
                self.late.add(ix,native.expand(len(ix),-1,-1,-1,-1),native_p.expand(len(ix),-1,-1))
        if gate.any():""")
        edit(opt,"                return top[:,gate],pick[:,gate]", """                ix=indices if indices is not None else torch.arange(start,start+n,device='cuda')
                prob=y['probability'].index_select(1,sel)
                self.late.add(ix,torch.where(gate[None,:,None,None,None],mu,native[None]),
                              torch.where(gate[None,:,None],prob,native_p[None]))
                return top[:,gate],pick[:,gate]""")
    planner=folder/'research_planner.py'
    edit(planner,'                local,choices=self.forecast.predict',"""                from late import LateRisk
                self.forecast.late=LateRisk(features,plan,ids,objects,vp,self.config['temperature'],self.take,self.inverse)
                local,choices=self.forecast.predict""")
    edit(planner,'        contact = None\n        selected=self.choose(scores)',"""        contact = None
        risk_record=None
        if predictions is not None:
            from late import penalize
            late_risk=self.forecast.late.expanded()
            old=self.choose(scores)
            adjusted=penalize(scores,late_risk,self.config['late_weight'])
            assert np.array_equal(scores>0,adjusted>0)
            scores=adjusted
            candidate=self.choose(scores)
            risk_record=dict(before=int(old),after=int(candidate),maximum=float(late_risk.max()),
                             risk_before=float(late_risk[old]),risk_after=float(late_risk[candidate]))
        selected=self.choose(scores)""")
    edit(planner,'        if hasattr(self,\'report\'):self.report',"""        if risk_record is not None:
            risk_record['risk_final']=float(late_risk[selected])
        record['late_risk']=risk_record
        if hasattr(self,'report'):self.report""")

if __name__=='__main__': stage(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
