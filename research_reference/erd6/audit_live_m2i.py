from pathlib import Path
import sys,json,numpy as np,torch
R=Path('/mnt/d/nuPlan/rad_paper_candidates/pdm_endpnet_top1_r1');sys.path.insert(0,str(R))
from m2i_live import RelationPredictor
m=RelationPredictor('/mnt/d/nuPlan/WOMD_interhub_m2i/sources/model.25.bin')
m.args.log_dir=str(R/'m2i_logs');Path(m.args.log_dir).mkdir(exist_ok=True)
t=np.zeros((3,91,7),np.float32);t[:,:11,2:4]=[4.5,2];t[:,:11,5]=5
for i in range(3):t[i,:11,0]=np.arange(11)*.5+i*10
t[2,:11,1]=3.5;vm=np.zeros((3,91),np.int32);vm[:,:11]=1
xy=np.c_[np.arange(-40,81,dtype=np.float32),np.zeros(121,np.float32),np.zeros(121,np.float32)]
d={'roadgraph_samples/xyz':xy,'roadgraph_samples/dir':np.tile(np.array([1.,0.,0.],np.float32),(121,1)),'roadgraph_samples/type':np.full(121,2,np.int32),'roadgraph_samples/id':np.zeros(121,np.int32),'roadgraph_samples/valid':np.ones(121,np.int32)}
for k in ['x','y','state','valid','id']:d['traffic_light_state/current/'+k]=np.zeros(0,np.float32 if k in ['x','y'] else np.int32)
mp=m.encode(t,vm,np.ones(3,np.int32),d);p=m.probabilities([mp]);mp.update(labels=np.zeros((80,2)),labels_is_valid=np.zeros(80),interaction_label=2,scenario_id=b'audit')
import m2i_globals;m2i_globals.sun_1_pred_relations={}
with torch.inference_mode():m.model([mp],'cuda')
saved=m2i_globals.sun_1_pred_relations['audit'];official=saved[1].float().exp().cpu().numpy();official/=official.sum()
np.testing.assert_allclose(p[0],official,atol=.001,rtol=.002)
assert np.isfinite(p).all() and abs(p.sum()-1)<1e-5
out=dict(passed=True,strict_checkpoint_load=True,checkpoint_sha256=m.checkpoint_hash,official_forward_probability_parity=True,max_probability_difference=float(abs(p[0]-official).max()),history_only_inputs=True,synthetic_pair_smoke=True)
(R/'m2i_unit_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
