"""Matched saved-observation check for candidate-extension batching."""
import os,json,collections,collections.abc,time
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
roots=sorted((bootstrap.REPO/'outputs/research/dev13_pdm4_cv').glob('*/complete.json'))
report=[]
for done in roots:
 root=done.parent;log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
 for step in (0,30,75,125):
  if step>=len(log.simulation_history.data):continue
  sample=log.simulation_history.data[step];results=[]
  for fast in (False,True):
   config=dict(name='generation_check',prediction='cv',horizon=4,consistent_tracking=True,fast_generation=fast,stopping_candidates=True)
   f=bootstrap.OUTPUT/'generation_config.json';f.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(f)
   p=ResearchPlanner();p.initialize(log.planner.init)
   began=time.perf_counter();raw,_,tracked=p.generate(sample.ego_state,sample.observation,sample.traffic_light_status);elapsed=time.perf_counter()-began
   scores=p.score(tracked[:,:41],sample.ego_state,p.base._observation)
   results.append((raw,tracked,scores,elapsed))
  a,b=results
  np.testing.assert_allclose(a[0],b[0],rtol=0,atol=1e-9)
  np.testing.assert_allclose(a[1],b[1],rtol=0,atol=1e-9)
  np.testing.assert_allclose(a[2],b[2],rtol=0,atol=1e-10)
  assert a[2].argmax()==b[2].argmax()
  report.append(dict(token=root.name,step=step,raw_error=float(abs(a[0]-b[0]).max()),tracked_error=float(abs(a[1]-b[1]).max()),same_winner=True,reference_s=a[3],optimized_s=b[3]))
  (bootstrap.OUTPUT/'generation_agreement.json').write_text(json.dumps(report,indent=2))
 print(root.name,'passed',flush=True)
