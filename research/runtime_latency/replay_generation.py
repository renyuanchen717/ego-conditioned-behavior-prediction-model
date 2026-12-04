"""CPU-only matched generation and alternate branch replay; no neural inference."""
import json,os,sys,time,importlib.util
from pathlib import Path
import numpy as np
import bootstrap
repo=Path(os.environ['ECP_ROOT']);work=Path(os.environ['VE_WORK']);out=Path(os.environ['VE_OUTPUT'])
sys.path[:0]=[str(repo/'research/interplan_ve'),str(work/'backend'),str(repo/'planners/ve_hybrid/evaluated_snapshot/runtime_interplan80'),str(repo/'planners/ve_hybrid/runtime'),str(repo/'research'),str(repo/'third_party/tuplan_garage')]
spec=importlib.util.spec_from_file_location('ve_predictor',repo/'planners/ve_hybrid/runtime/ve_predictor.py')
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization
from research_planner import ResearchPlanner
from rad_topology import PaperRAD
config=json.loads((repo/'research/interplan_ve/multi_clearance.json').read_text())
config['prediction']='cv'
cfg=out/'generator.json';cfg.write_text(json.dumps(config))
os.environ['RESEARCH_CONFIG']=str(cfg)
for token in ('168c4e592f1b5984-s1','2d62c3139aa95007-s12','d480a5d2b0fe5fe6-dhgloa'):
    file=next((work/'experiments/multiple-clearances').rglob(token+'.msgpack.xz'))
    log=SimulationLog.load_data(file)
    init=PlannerInitialization(log.scenario.get_route_roadblock_ids(),log.scenario.get_mission_goal(),log.scenario.map_api)
    base=ResearchPlanner();base.initialize(init)
    alt=PaperRAD(init.map_api,init.route_roadblock_ids,np.empty((0,81,3)))
    for i in (0,1,2,5,10,15):
        sample=log.simulation_history.data[i]
        args=(sample.ego_state,sample.observation,list(sample.traffic_light_status))
        start=time.perf_counter()
        raw,_,tracked=base.generate(*args);base_s=time.perf_counter()-start
        start=time.perf_counter()
        r=alt.generate(*args);alt_s=time.perf_counter()-start
        np.savez(out/f'{token}-{i}.npz',raw=raw,tracked=tracked,alternate=r['raw'],alternate_tracked=r['tracked'])
        with (out/'timing.jsonl').open('a') as f:f.write(json.dumps(dict(token=token,step=i,primary=base_s,alternate=alt_s))+'\n')
