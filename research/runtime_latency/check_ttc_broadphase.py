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

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

for source in sorted((work/'runtime-output/three-plan-base-clean').glob('*/first_step.npz')):
    token = source.parent.name
    log = SimulationLog.load_data(next(base.rglob(token+'.msgpack.xz')))
    sample = log.simulation_history.data[0]
    ego = sample.ego_state
    p = ResearchPlanner()
    p.initialize(PlannerInitialization(log.scenario.get_route_roadblock_ids(),log.scenario.get_mission_goal(),log.scenario.map_api))
    p.generate(ego,sample.observation,list(sample.traffic_light_status))
    p.lattice_indices = json.loads((source.parent/'steps.jsonl').read_text().splitlines()[0])['lattice_indices']
    from fast_relation import FastRelation
    from m2i_live import RelationPredictor
    encoder=object.__new__(FastRelation)
    map_checks=0
    for frame in log.simulation_history.data[:18]:
        point=frame.ego_state.center.point
        origin=frame.ego_state.rear_axle.point.array
        expected=RelationPredictor.roadgraph(encoder,log.scenario.map_api,point,origin)
        os.environ['VE_RELATION_MAP_CACHE']='1'
        actual=encoder.roadgraph(log.scenario.map_api,point,origin)
        assert set(actual)==set(expected)
        for key in expected:
            np.testing.assert_array_equal(actual[key],expected[key])
        map_checks+=1
    objects = {o.track_token:o for o in sample.observation.tracked_objects}
    with np.load(source,allow_pickle=True) as data:
        raw,pred,ids = data['raw'],data['predictions'],data['ids'].tolist()
    rows = {}
    for arm in ('reference','broadphase'):
        os.environ.pop('VE_ROLLOUT_LIBRARY',None)
        os.environ.pop('VE_PROFILE_CHOLESKY',None)
        if True:
            os.environ['VE_ROLLOUT_LIBRARY']=os.environ['VE_COMPARE_LIBRARY']
        os.environ.pop('VE_TTC_REUSE',None)
        if arm == 'ttc':
            os.environ['VE_TTC_REUSE']='1'
        if arm in ('solve','ttc'):
            os.environ['VE_PROFILE_CHOLESKY']='1'
        os.environ.pop('VE_TTC_BROADPHASE',None)
        if arm=='broadphase':os.environ['VE_TTC_BROADPHASE']=os.environ['VE_KERNEL_PATH']
        simulator = PDMSimulator(TrajectorySampling(num_poses=80,interval_length=.1))
        tracked = simulator.simulate_proposals(raw,ego)
        timings=[]
        for _ in range(5):
            started=time.perf_counter()
            tracked=simulator.simulate_proposals(raw,ego)
            timings.append((time.perf_counter()-started)*1000)
        states = tracked[:,:41]
        cv = p.score(states,ego,p.base._observation).copy()
        scores = p.conditional_scores(states,ego,pred,ids,objects,cv_scorer=p.scorer) if pred.ndim==4 else cv
        outputs = [np.array(x,copy=True) for x in (tracked, cv, scores, p.scorer._multi_metrics,
                    p.scorer._ttc_time_idcs, p.scorer._collision_time_idcs)]
        if arm=='reference': reference=outputs
        rows[arm] = dict(map_frames=map_checks, max_state_abs=float(np.max(np.abs(tracked-reference[0]))),
                     tracker_ms=timings, max_cv_abs=float(np.max(np.abs(cv-reference[1]))),
                     max_score_abs=float(np.max(np.abs(scores-reference[2]))),
                     safety_exact=all(np.array_equal(a,b) for a,b in zip(outputs[3:],reference[3:])),
                     ranking_exact=bool(np.array_equal(np.argsort(scores,kind='stable'),np.argsort(reference[2],kind='stable'))),
                     selection=int(p.choose(scores)), candidates=len(raw))
    assert rows['broadphase']['safety_exact'] and rows['broadphase']['ranking_exact'] and rows['broadphase']['max_score_abs']==0 and rows['broadphase']['max_cv_abs']==0
    (out/(token+'.json')).write_text(json.dumps(rows,indent=2))
