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
from ve_predictor import PredictionMixin, FrozenFeatures, EForecast
import types,threading
out=Path(os.environ['VE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
row=json.loads(Path('/mnt/d/nuPlan/FlowPlanner_C0_benchmark/test14-hard_manifest.json').read_text())['scenarios'][0]
db=row['db_file'];token=row['token']
with sqlite3.connect('file:'+db+'?mode=ro',uri=True) as con:
 ts=con.execute('select timestamp from lidar_pc where token=?',(bytes.fromhex(token),)).fetchone()[0];city=con.execute('select location from log limit 1').fetchone()[0]
city={'las_vegas':'us-nv-las-vegas-strip','boston':'us-ma-boston','pittsburgh':'us-pa-pittsburgh-hazelwood','singapore':'sg-one-north'}.get(city,city)
scene=NuPlanScenario('/mnt/d/nuPlan',db,token,ts,row['scenario_type'],'/home/rc55937/BeTop_nuplan_finetuning/test14_native/maps','nuplan-maps-v1.0',city,None,get_pacifica_parameters())
hist=SimulationHistoryBuffer.initialize_from_scenario(21,scene,DetectionsTracks)

planner=PredictionMixin();planner.set_random_seed(42)
planner._map_api=scene.map_api;ego,obs=hist.current_state
planner._offset_x=ego.center.x;planner._offset_y=ego.center.y
planner._exo_agents={}
for obj in sorted(obs.tracked_objects.tracked_objects,key=lambda o:o.center.distance_to(ego.center))[:192]:
 dynamic=hasattr(obj,'velocity');v=obj.velocity if dynamic else types.SimpleNamespace(x=0.,y=0.)
 planner._exo_agents[obj.track_token]=types.SimpleNamespace(X=obj.center.x-planner._offset_x,Y=obj.center.y-planner._offset_y,heading=obj.center.heading,speed=float(np.hypot(v.x,v.y)),_velocity_x=v.x,_velocity_y=v.y,_dynamic=dynamic)
for key in ['pred_traj_x','pred_traj_y','pred_traj_v','pred_traj_theta','pred_traj_theta_cos','pred_traj_theta_sin']:
 setattr(planner,key,planner.aligned_array((192,6,48)))
planner.pred_pi=planner.aligned_array((192,6))
planner.frozen=FrozenFeatures(os.environ['NDPNET_CHECKPOINT'],'cuda');planner.conditioner=EForecast();planner.signal_history=[];planner.prediction_lock=threading.Lock()
inp=PlannerInput(SimulationIteration(ego.time_point,0),hist,list(scene.get_traffic_light_status_at_iteration(0)))
t=time.perf_counter();planner.prepare_prediction(inp)
v=ego.dynamic_car_state.speed;theta=ego.center.heading
plan=np.stack([np.arange(41)*.2*v*np.cos(theta),np.arange(41)*.2*v*np.sin(theta),np.full(41,theta)],-1)
result=planner.conditional_predictions(np.stack([plan,plan]),0)
if result is not None:
 assert len(result)==2
 for a,b in zip(result[0],result[1]):np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5)
report=dict(token=token,prediction_adapter_passed=True,elapsed_seconds=time.perf_counter()-t,target_count=len(planner.target_ids),reactor_count=int(sum(planner.conditioner.relations['ego_influencer'])),conditional_invoked=result is not None)
(out/'prediction_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
