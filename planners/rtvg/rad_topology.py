"""Paper-based RAD candidates on unmodified official PDM. Not an official RAD release."""
import environment
import numpy as np
from shapely.geometry import Point, LineString
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.batch_idm_policy import BatchIDMPolicy
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_proposal import PDMProposalManager
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_generator import PDMGenerator
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import get_drivable_area_map
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import parallel_discrete_path
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

SPEEDS = [.2,.4,.6,.8,1.]
def policies():
    return BatchIDMPolicy(fallback_target_velocity=15.,speed_limit_fraction=SPEEDS,
                          min_gap_to_lead_agent=1.,headway_time=1.5,accel_max=1.5,decel_max=3.)

def local_xy(xy, ego):
    c,s=np.cos(ego.rear_axle.heading),np.sin(ego.rear_axle.heading)
    return (xy-ego.rear_axle.point.array) @ np.array([[c,-s],[s,c]])

class PaperRAD:
    def __init__(self, map_api, route_ids, vocabulary, horizon_s=8., include_opposing=True):
        self.sampling=TrajectorySampling(num_poses=round(horizon_s/.1),interval_length=.1)
        self.base=PDMClosedPlanner(self.sampling,self.sampling,policies(),[-1.,1.],150.)
        self.base._map_api=map_api;self.base._load_route_dicts(route_ids)
        self.map_api=map_api;self.vocabulary=np.asarray(vocabulary)
        assert self.vocabulary.ndim==3 and self.vocabulary.shape[1:]==(81,3)
        self.include_opposing=include_opposing;self.calls=0
        self._static_paths = {}

    def _branch_paths(self, start, reverse=False):
        # Deterministic bounded graph enumeration, a documented alternative to unknown RAD search.
        queue=[([start],0.)]; done=[]
        while queue and len(done)<8:
            seq,length=queue.pop(0); last=seq[-1]
            edges=last.incoming_edges if reverse else last.outgoing_edges
            nexts=[e for e in sorted(edges,key=lambda e:e.id) if e.id not in {n.id for n in seq}]
            length=sum(n.baseline_path.linestring.length for n in seq)
            if length>=150 or len(seq)>=30 or not nexts:
                done.append(seq);continue
            queue.extend((seq+[e],length) for e in nexts)
            queue=queue[:128]
        result=[]
        for seq in done:
            states=[]
            for lane in seq:
                points=lane.baseline_path.discrete_path
                if reverse: points=[StateSE2(p.x,p.y,float(np.arctan2(np.sin(p.heading+np.pi),np.cos(p.heading+np.pi)))) for p in reversed(points)]
                states.extend(points)
            if len(states)>1:result.append((states,[e.id for e in seq]))
        return result

    def generate(self, ego, observation, lights):
        b=self.base
        if self.calls==0:b._route_roadblock_correction(ego)
        b._drivable_area_map=get_drivable_area_map(self.map_api,ego,150.)
        start=b._get_starting_lane(ego)
        b._centerline=PDMPath(b._get_discrete_centerline(start)) # official route Dijkstra refreshed each call
        paths=[(b._centerline.discrete_path,[start.id],'route')]
        near=self.map_api.get_proximal_map_objects(ego.rear_axle.point,20.,[SemanticMapLayer.LANE])[SemanticMapLayer.LANE]
        seen={start.id}
        for lane in sorted(near,key=lambda e:e.id):
            if lane.id in seen:continue
            line=lane.baseline_path.linestring; p=line.interpolate(line.project(Point(*ego.rear_axle.point.array)))
            loc=local_xy(np.array([[p.x,p.y]]),ego)[0]
            if abs(loc[0])>8 or abs(loc[1])>12 or abs(loc[1])<1.5:continue
            points=lane.baseline_path.discrete_path
            nearest=min(points,key=lambda s:(s.x-p.x)**2+(s.y-p.y)**2)
            angle=np.arctan2(np.sin(nearest.heading-ego.rear_axle.heading),np.cos(nearest.heading-ego.rear_axle.heading))
            reverse=abs(angle)>np.deg2rad(135)
            if not reverse and abs(angle)>np.deg2rad(45):continue
            if reverse and not self.include_opposing:continue
            seen.add(lane.id)
            tag=('opposing_' if reverse else 'adjacent_')+('left' if loc[1]>0 else 'right')
            branch_key = (lane.id, reverse)
            if branch_key not in self._static_paths:
                self._static_paths[branch_key] = self._branch_paths(lane, reverse)
            paths.extend((points,ids,tag) for points,ids in self._static_paths[branch_key])
        pdm_paths=[]; metadata=[]; unique=set()
        for points,ids,tag in paths:
            # Exact geometric duplicate paths only. No candidate truncation or safety pruning.
            for offset in [0.,-1.,1.]:
                geometry_key = (tuple(ids), tag.startswith('opposing_'), offset)
                if tag != 'route' and geometry_key in self._static_paths:
                    key, path = self._static_paths[geometry_key]
                    if key not in unique:
                        unique.add(key)
                        pdm_paths.append(path)
                        metadata.append(dict(source='official_pdm_idm',topology=tag,lane_ids=ids,offset_m=offset))
                    continue
                shifted=points if offset==0 else parallel_discrete_path(points,offset)
                # Preserve original route geometry byte-for-byte for upstream parity.
                clean=list(shifted) if tag=='route' else [shifted[0]]
                if tag!='route':
                    for s in shifted[1:]:
                        if np.linalg.norm(s.point.array-clean[-1].point.array)>1e-6:clean.append(s)
                if len(clean)<2:continue
                key=tuple(np.round(np.array([[s.x,s.y,s.heading] for s in clean]).ravel(),5))
                if key in unique:continue
                path = PDMPath(clean)
                if tag != 'route':
                    self._static_paths[geometry_key] = (key, path)
                unique.add(key);pdm_paths.append(path)
                metadata.append(dict(source='official_pdm_idm',topology=tag,lane_ids=ids,offset_m=offset))
        manager=PDMProposalManager(pdm_paths,policies());manager.update(start.speed_limit_mps)
        obs=PDMObservation(self.sampling,self.sampling,150.)
        signal_lanes=dict(b._route_lane_dict)
        for _,ids,_ in paths:
            for uid in ids:
                if uid in signal_lanes:continue
                for layer in (SemanticMapLayer.LANE_CONNECTOR,SemanticMapLayer.LANE):
                    obj=self.map_api.get_map_object(uid,layer)
                    if obj is not None:signal_lanes[uid]=obj;break
        obs.update(ego,observation,list(lights),signal_lanes)
        generator=PDMGenerator(self.sampling,self.sampling)
        idm=generator.generate_proposals(ego,obs,manager).copy()
        meta=[dict(metadata[manager[i].lateral_idx],candidate_id=f'idm_{i:04d}',
                   speed_fraction=SPEEDS[manager[i].longitudinal_idx]) for i in range(len(manager))]
        n=self.sampling.num_poses+1
        v=self.vocabulary[:,:n,:].copy();c,s=np.cos(ego.rear_axle.heading),np.sin(ego.rear_axle.heading)
        v[:,:,:2]=v[:,:,:2] @ np.array([[c,s],[-s,c]])+ego.rear_axle.point.array
        v[:,:,2]=np.arctan2(np.sin(v[:,:,2]+ego.rear_axle.heading),np.cos(v[:,:,2]+ego.rear_axle.heading))
        vocab=np.zeros((len(v),n,idm.shape[-1]));vocab[:,:,:3]=v
        # PDM tracks SE2 reference; populate derivative channels for exported diagnostics.
        vocab[:,:,3:5]=np.gradient(v[:,:,:2],.1,axis=1)
        vocab[:,:,5:7]=np.gradient(vocab[:,:,3:5],.1,axis=1)
        meta.extend(dict(candidate_id=f'vocab_{i:04d}',source='training_vocabulary',vocabulary_index=i) for i in range(len(vocab)))
        raw=np.concatenate([idm,vocab]);tracked=PDMSimulator(self.sampling).simulate_proposals(raw.copy(),ego)
        self.calls+=1
        assert np.isfinite(raw).all() and np.isfinite(tracked).all()
        return dict(raw=raw,tracked=tracked,metadata=meta,paths=pdm_paths,
                    topology_paths=len(paths),idm_count=len(idm),vocabulary_count=len(vocab),
                    map_api=self.map_api,start_lane=start.id,ego=ego,
                    audit=dict(topology_rebuilt=True,call=self.calls,upstream='b51d5d04fac1bd4389653b9ab2ff73ea88f435a3',
                               horizon_s=self.sampling.time_horizon,flow_planner_used=False))
