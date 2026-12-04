"""Use archived initial observations and forecast tensors to check both conditional scoring paths."""
import json,os,sys,importlib.util,time
from pathlib import Path
import numpy as np
import bootstrap
repo=Path(os.environ['ECP_ROOT']);work=Path(os.environ['VE_WORK'])
sys.path[:0]=[str(repo/'research/interplan_ve'),str(work/'backend'),str(repo/'planners/ve_hybrid/evaluated_snapshot/runtime_interplan80'),str(repo/'planners/ve_hybrid/runtime'),str(repo/'research'),str(repo/'third_party/tuplan_garage')]
spec=importlib.util.spec_from_file_location('ve_predictor',repo/'planners/ve_hybrid/runtime/ve_predictor.py')
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization
from research_planner import ResearchPlanner
out=Path(os.environ['VE_OUTPUT']);base=work/'experiments/multiple-clearances'
cfg=json.loads((repo/'research/interplan_ve/multi_clearance.json').read_text());cfg['prediction']='cv'
cfgpath=out/'config.json';cfgpath.write_text(json.dumps(cfg));os.environ['RESEARCH_CONFIG']=str(cfgpath)
for row in json.loads((base/'scenario_manifest.json').read_text()):
    token=row['token'];done=out/(token+'.json')
    if done.exists():continue
    root=next(d/token for d in (base/'runs',base/'complement/runs') if (d/token/'complete.json').is_file())
    log=SimulationLog.load_data(next(root.rglob('*.msgpack.xz')))
    sample=log.simulation_history.data[0];ego=sample.ego_state
    p=ResearchPlanner();p.initialize(PlannerInitialization(log.scenario.get_route_roadblock_ids(),log.scenario.get_mission_goal(),log.scenario.map_api))
    p.generate(ego,sample.observation,list(sample.traffic_light_status))
    record=json.loads(next((root/'steps.jsonl').open()))
    p.lattice_indices=record.get('lattice_indices',[])
    objects={o.track_token:o for o in sample.observation.tracked_objects}
    with np.load(root/'first_step.npz',allow_pickle=True) as data:
        states=data['tracked8'][:,:41];pred=data['predictions'];ids=data['ids'].tolist()
    if pred.ndim!=4:
        done.write_text(json.dumps(dict(token=token,targets=0)));continue
    results=[];times=[]
    from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
    fast=PDMOccupancyMap.points_in_polygons
    def exhaustive(m,points):
        import shapely.vectorized
        return np.asarray([shapely.vectorized.contains(g,points[:,0],points[:,1]) for g in m._geometries])
    for reuse in (False,True):
        PDMOccupancyMap.points_in_polygons=fast if reuse else exhaustive
        before=time.perf_counter()
        cv=p.score(states,ego,p.base._observation)
        start=before
        s=p.conditional_scores(states,ego,pred,ids,objects,cv_scorer=p.scorer if reuse else None)
        times.append(time.perf_counter()-start)
        results.append([s,*[getattr(p.scorer,n).copy() for n in ['_multi_metrics','_weighted_metrics','_ttc_time_idcs','_collision_time_idcs','_progress_raw']]])
    for a,b in zip(*results):np.testing.assert_array_equal(a,b)
    done.write_text(json.dumps(dict(token=token,targets=len(ids),candidates=len(states),reference_s=times[0],reuse_s=times[1],exact=True)))
