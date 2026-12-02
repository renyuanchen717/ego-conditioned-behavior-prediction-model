"""Paired exact geometry-cache validation on 52 recorded development inputs."""
import os,json,collections,collections.abc,io,time
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
from shapely.geometry.base import BaseGeometry
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
root=bootstrap.REPO/'outputs/research/dev13_adaptive_balanced4';report=[]
for done in sorted(root.glob('*/complete.json')):
 scenario=done.parent;log=SimulationLog.load_data(next(scenario.glob('simulation_log/**/*.msgpack.xz')))
 for step in (0,30,75,125):
  if step>=len(log.simulation_history.data):continue
  sample=log.simulation_history.data[step];results={}
  for cached in ((False,True) if step%2==0 else (True,False)):
   config=json.loads((root/'config.json').read_text());config.update(prediction='cv',cache_leader_geometry=cached)
   file=bootstrap.OUTPUT/'config.json';file.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(file)
   planner=ResearchPlanner();planner.initialize(log.planner.init);project=BaseGeometry.project
   began=time.perf_counter();raw,_,tracked=planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status);elapsed=time.perf_counter()-began
   assert BaseGeometry.project is project and '_get_intersecting_objects' not in planner.base._generator.__dict__
   scores=planner.score(tracked[:,:41],sample.ego_state,planner.base._observation)
   results[cached]=(raw,tracked,scores,planner.choose(scores),elapsed,getattr(planner,'generation_cache_stats',{}))
  reference,optimized=results[False],results[True]
  for a,b in zip(reference[:3],optimized[:3]):np.testing.assert_array_equal(a,b)
  assert reference[3]==optimized[3]
  report.append(dict(token=scenario.name,step=step,raw_tracked_scores_bitwise_equal=True,same_winner=True,reference_s=reference[4],optimized_s=optimized[4],cache=optimized[5]))
  (bootstrap.OUTPUT/'generation_cache_agreement.json').write_text(json.dumps(report,indent=2)+'\n')
 print(scenario.name,'passed',flush=True)
print('checks',len(report),'median reference',np.median([r['reference_s'] for r in report]),'median cached',np.median([r['optimized_s'] for r in report]))
