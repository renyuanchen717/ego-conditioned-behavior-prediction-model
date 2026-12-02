"""Single-step real-scene integration check before long-running evaluation."""
import bootstrap,json,sqlite3,os,time
from pathlib import Path
import numpy as np
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization,PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from planner import VEHybridPlanner
out=Path(os.environ['VE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
rows=json.loads(Path('/mnt/d/nuPlan/FlowPlanner_C0_benchmark/test14-hard_manifest.json').read_text())['scenarios']
row=next(x for x in rows if x['scenario_type']=='following_lane_with_lead')
db=row['db_file'];token=row['token']
with sqlite3.connect('file:'+db+'?mode=ro',uri=True) as con:
 ts=con.execute('select timestamp from lidar_pc where token=?',(bytes.fromhex(token),)).fetchone()[0];city=con.execute('select location from log limit 1').fetchone()[0]
city={'las_vegas':'us-nv-las-vegas-strip','boston':'us-ma-boston','pittsburgh':'us-pa-pittsburgh-hazelwood','singapore':'sg-one-north'}.get(city,city)
scene=NuPlanScenario('/mnt/d/nuPlan',db,token,ts,row['scenario_type'],'/home/rc55937/BeTop_nuplan_finetuning/test14_native/maps','nuplan-maps-v1.0',city,None,get_pacifica_parameters())
hist=SimulationHistoryBuffer.initialize_from_scenario(21,scene,DetectionsTracks)
planner=VEHybridPlanner(8.,.1,scene)
planner.initialize(PlannerInitialization(scene.get_route_roadblock_ids(),scene.get_mission_goal(),scene.map_api))
inp=PlannerInput(SimulationIteration(hist.current_state[0].time_point,0),hist,list(scene.get_traffic_light_status_at_iteration(0)))
t=time.perf_counter();traj=planner.compute_planner_trajectory(inp);elapsed=time.perf_counter()-t
pts=traj.get_sampled_trajectory();arr=np.array([[p.center.x,p.center.y,p.center.heading] for p in pts]);assert arr.shape==(81,3) and np.isfinite(arr).all()
report=dict(token=token,passed=True,points=len(pts),elapsed_seconds=elapsed,conditional_batches=planner._ve_calls,relations=planner.conditioner.last)
(out/'integration_dynamic.json').write_text(json.dumps(report,indent=2));np.save(out/'trajectory.npy',arr);print(json.dumps(report),flush=True)
