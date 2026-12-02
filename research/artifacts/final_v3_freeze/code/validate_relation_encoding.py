"""Check actual M2I vector inputs with unused raster preprocessing disabled.

This is a CPU feature-equivalence check, not a planner latency measurement.
Only current/past observations from saved development rollouts are supplied.
"""
import os,json,collections,collections.abc,io,time
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
from m2i_live import RelationPredictor
from fast_relation import FastRelation
from direct_dm2i_live_context import context
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
torch.set_num_threads(1)
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
original=RelationPredictor(os.environ['M2I_CHECKPOINT'],device='cpu')
fast=FastRelation.__new__(FastRelation);fast.__dict__.update(original.__dict__)
fast.skip_raster_preprocessing=True;fast.verify=False;fast.calls=0
records=[];label={}
def encode(trajectory,valid,types,decoded):
 results={};times={}
 for optimized in ((False,True) if len(records)%2==0 else (True,False)):
  begin=time.perf_counter()
  results[optimized]=(FastRelation.encode(fast,trajectory,valid,types,decoded) if optimized else original.encode(trajectory,valid,types,decoded))
  times[optimized]=time.perf_counter()-begin
 a,b=results[False],results[True]
 np.testing.assert_array_equal(a['matrix'],b['matrix'])
 assert a['polyline_spans']==b['polyline_spans'] and a['map_start_polyline_idx']==b['map_start_polyline_idx']
 assert 'image' not in b
 records.append(dict(**label,matrix_exact=True,spans_exact=True,reference_s=times[False],optimized_s=times[True],vectors=len(a['matrix'])))
 return b
fast.encode=encode
# The check stops at model inputs; no inference result is claimed here.
fast.probabilities=lambda mappings:np.full((len(mappings),3),1/3,np.float32)
root=bootstrap.REPO/'outputs/research/dev13_adaptive_balanced4'
for token in ['71defab6a2b25352','9ba961ad7d17532f','95cfa74b1fcb54d3']:
 matches=list(root.glob(token+'*/simulation_log/**/*.msgpack.xz'))
 if not matches and token.startswith('9ba'):matches=list(root.glob('9ba*/simulation_log/**/*.msgpack.xz'))
 assert len(matches)==1,(token,matches)
 log=SimulationLog.load_data(matches[0]);history=log.simulation_history.data
 for step in (25,75,125):
  samples=history[max(0,step-20):step+1];current=samples[-1]
  buffer=SimulationHistoryBuffer.initialize_from_list(21,[s.ego_state for s in samples],[s.observation for s in samples],sample_interval=.1)
  inp=PlannerInput(SimulationIteration(current.ego_state.time_point,step),buffer,current.traffic_light_status)
  ctx,origin=context(inp,log.planner.init.map_api)
  label=dict(token=token,step=step)
  fast.predict(ctx,[u for u in ctx['metadata']['ordered_track_ids'] if u!='ego'],log.planner.init.map_api,current.ego_state,origin)
  print(token,step,'pairs checked',len(records),flush=True)
report=dict(scope='Exact vector-input equality only; CPU timings under concurrent experiment load.',pairs=len(records),checks=records,reference_median_s=float(np.median([x['reference_s'] for x in records])),optimized_median_s=float(np.median([x['optimized_s'] for x in records])))
(bootstrap.OUTPUT/'relation_encoding_agreement.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='checks'})
