"""Compare chosen rollout's first step with the actual simulator transition."""
import os,json,collections,collections.abc,io
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from nuplan.planning.simulation.simulation_log import SimulationLog
cases=[('dev13_pdm4_cv',t) for t in ['95cfa74b1fcb54d3','9ba961ad7d17532f','6f8b93c7fa935f0c']]+[('obstacle_v2_topology','95cfa74b1fcb54d3-s0')]
report=[]
for name,token in cases:
 root=bootstrap.REPO/'outputs/research'/name/token
 log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
 first=json.loads((root/'steps.jsonl').read_text().splitlines()[0]);assert not first['brake']
 rollout=np.load(root/'first_step.npz',allow_pickle=True)['tracked8'][first['selected']]
 actual=log.simulation_history.data[1].ego_state
 error=np.array(actual.rear_axle.serialize())-rollout[1,:3];error[2]=np.arctan2(np.sin(error[2]),np.cos(error[2]))
 report.append(dict(experiment=name,token=token,position_error_m=float(np.linalg.norm(error[:2])),heading_error_rad=float(abs(error[2])),time_delta_s=(actual.time_point.time_us-log.simulation_history.data[0].ego_state.time_point.time_us)/1e6))
(bootstrap.REPO/'research/reports/controller_agreement.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
