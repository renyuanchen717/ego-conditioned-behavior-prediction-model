import numpy as np, time
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.actor_state.car_footprint import CarFootprint
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.leader_footprint import leading_boxes
rng=np.random.default_rng(3407)
poses=rng.normal(size=(500,3))*[3e5,6e6,3]
poses[:10,2]=np.linspace(-np.pi,np.pi,10)
params=get_pacifica_parameters()
start=time.perf_counter()
ref=[CarFootprint.build_from_rear_axle(StateSE2(*p),params).oriented_box.geometry for p in poses]
reference=time.perf_counter()-start
start=time.perf_counter()
new=[box for batch in np.array_split(poses,100) for box in leading_boxes(batch,params,{})]
elapsed=time.perf_counter()-start
for a,b in zip(ref,new):np.testing.assert_array_equal(np.asarray(a.exterior.coords),np.asarray(b.exterior.coords))
print('exact polygons',len(new),'reference s',reference,'batched s',elapsed)
