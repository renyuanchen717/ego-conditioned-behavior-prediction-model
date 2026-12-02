"""Sample current static clearance and road coverage; no future observations.

This optimistic spatial diagnostic ignores moving traffic and vehicle dynamics.
It cannot certify that a sampled corridor is executable, or that an unsampled
continuous maneuver is impossible.
"""
import argparse
import collections
import collections.abc
import io
import json
import os
from pathlib import Path
import numpy as np
collections.Generator = collections.abc.Generator
np.bool = np.bool_
import bootstrap
import torch
torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
import shapely
from shapely.geometry import Point
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog

p = argparse.ArgumentParser()
p.add_argument('scenario', type=Path)
p.add_argument('--step', type=int, default=0)
a = p.parse_args()
log = SimulationLog.load_data(next(a.scenario.glob('simulation_log/**/*.msgpack.xz')))
config = json.loads((a.scenario.parent / 'config.json').read_text())
config['prediction'] = 'cv'
config_path = bootstrap.OUTPUT / 'inspection_config.json'
config_path.write_text(json.dumps(config))
os.environ['RESEARCH_CONFIG'] = str(config_path)
planner = ResearchPlanner()
planner.initialize(log.planner.init)
for sample in log.simulation_history.data[:a.step + 1]:
    planner.generate(sample.ego_state, sample.observation, sample.traffic_light_status)
ego = sample.ego_state
path = planner.base._centerline
start = path.linestring.project(Point(*ego.rear_axle.point.array))
stations = np.arange(0., min(65., path.length - start), .5)
offsets = np.arange(-8., 8.001, .25)
poses = path.interpolate(start + stations, as_array=True)
vp = ego.car_footprint.vehicle_parameters
centers = poses[:, None, :2] + np.stack([-np.sin(poses[:, 2]), np.cos(poses[:, 2])], -1)[:, None] * offsets[None, :, None]
centers += vp.rear_axle_to_center * np.stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])], -1)[:, None]
local = np.array([[vp.length/2, vp.width/2], [vp.length/2, -vp.width/2], [-vp.length/2, -vp.width/2], [-vp.length/2, vp.width/2]])
c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
rotation = np.stack([c, -s, s, c], -1).reshape(-1, 2, 2)
corners = centers[:, :, None, :] + np.einsum('sij,kj->ski', rotation, local)[:, None]
boxes = shapely.polygons(corners.reshape(-1, 4, 2))
road = shapely.union_all(planner.base._drivable_area_map._geometries)
static = [o for o in sample.observation.tracked_objects if o.tracked_object_type.name in ('TRAFFIC_CONE', 'BARRIER', 'GENERIC_OBJECT') or (o.tracked_object_type.name == 'VEHICLE' and np.hypot(o.velocity.x, o.velocity.y) < .5)]
obstacles = shapely.union_all([o.box.geometry for o in static])
on_road = shapely.covers(road, boxes).reshape(len(stations), len(offsets))
collision = shapely.intersects(obstacles, boxes).reshape(on_road.shape)
free = on_road & ~collision
classification = np.where(~on_road, 0, np.where(collision, 1, 2))
fig, ax = plt.subplots(figsize=(10, 4))
from matplotlib.colors import ListedColormap
ax.imshow(classification.T, origin='lower', aspect='auto', extent=[stations[0], stations[-1], offsets[0], offsets[-1]], cmap=ListedColormap(['#b9b9b9', '#db6767', '#77b991']), interpolation='nearest', vmin=0, vmax=2)
ax.set(xlabel='Route station ahead of current rear axle (m)', ylabel='Lateral offset (m)', title=f'{a.scenario.name}, step {a.step}: gray off-road / red static overlap / green free')
fig.tight_layout()
fig.savefig(bootstrap.OUTPUT / 'static_corridor.png', dpi=180)
np.savez_compressed(bootstrap.OUTPUT / 'static_corridor.npz', stations=stations, offsets=offsets, on_road=on_road, collision=collision)
report = dict(source=str(a.scenario.resolve()), step=a.step, heading_assumption='Vehicle aligned with route tangent at each sampled station', spatial_resolution_m=dict(longitudinal=.5, lateral=.25), lateral_range_m=[-8, 8], no_free_sample_stations_m=stations[~free.any(axis=1)].tolist(), static_actor_tokens=[o.track_token for o in static], moving_traffic_ignored=True, dynamic_feasibility_checked=False, continuous_impossibility_claim=False, scope='Current observed static geometry and map only; footprint fully covered by the union of PDM drivable polygons.')
(bootstrap.OUTPUT / 'static_corridor.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
