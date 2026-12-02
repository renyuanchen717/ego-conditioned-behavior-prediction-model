"""Replay one saved decision with only its recorded current/past observations.

Use --source-code <frozen-output>/code to use a frozen planner implementation.
This is offline failure analysis, not a benchmark score or latency measurement.
"""
import argparse,os,sys,json,collections,collections.abc,io
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
p=argparse.ArgumentParser();p.add_argument('scenario',type=Path);p.add_argument('--step',type=int,required=True);p.add_argument('--source-code',type=Path);a=p.parse_args()
assert a.step>=10,'At least one second of recorded closed-loop history is required'
os.environ.setdefault('RESEARCH_REPO',str(Path(__file__).resolve().parents[1]))
if a.source_code:sys.path.insert(0,str(a.source_code.resolve()))
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
root=a.scenario.resolve();log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')));history=log.simulation_history.data
assert a.step<len(history)
config=json.loads((root.parent/'config.json').read_text());config['capture_iterations']=[a.step]
file=bootstrap.OUTPUT/'replay_config.json';file.write_text(json.dumps(config,indent=2));os.environ['RESEARCH_CONFIG']=str(file)
os.environ.setdefault('ERD6_CHECKPOINT',str(bootstrap.REPO/'checkpoints/erd6/conditional_best.pt'))
seed=json.loads((root.parent/'protocol.json').read_text())['seed']
np.random.seed(seed);torch.manual_seed(seed)
planner=ResearchPlanner();planner.initialize(log.planner.init)
for sample in history[:a.step]:
 planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
 planner.signals.append((sample.ego_state.time_point.time_s,sample.traffic_light_status));planner.signals=planner.signals[-21:]
planner.iteration=a.step
samples=history[max(0,a.step-20):a.step+1];current=samples[-1]
interval=(samples[-1].ego_state.time_point.time_s-samples[0].ego_state.time_point.time_s)/(len(samples)-1)
buffer=SimulationHistoryBuffer.initialize_from_list(21,[s.ego_state for s in samples],[s.observation for s in samples],sample_interval=interval)
input=PlannerInput(SimulationIteration(current.ego_state.time_point,a.step),buffer,current.traffic_light_status)
planner.compute_trajectory(input)
original=json.loads((root/'steps.jsonl').read_text().splitlines()[a.step]);replayed=json.loads((bootstrap.OUTPUT/'steps.jsonl').read_text().splitlines()[-1])
report=dict(source=str(root),step=a.step,original_selected=original['selected'],replayed_selected=replayed['selected'],max_score_difference=float(np.max(np.abs(np.array(original['scores'])-replayed['scores']))),future_ground_truth_used_in_planner=False)
(bootstrap.OUTPUT/'replay_agreement.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
assert report['original_selected']==report['replayed_selected']
np.testing.assert_allclose(original['scores'],replayed['scores'],rtol=0,atol=1e-8)
