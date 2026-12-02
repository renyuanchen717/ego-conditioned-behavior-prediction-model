"""Static route-lane graph distance to the mission-goal lane, in lane changes."""
import heapq
import numpy as np
from shapely.geometry import Point
from nuplan.common.maps.abstract_map_objects import Lane

class GoalLaneGraph:
    def __init__(self,base,goal):
        self.cost={};self.goal_id=None;lanes=base._route_lane_dict
        candidates=[];point=Point(*goal.point.array)
        for uid,lane in lanes.items():
            distance=lane.polygon.distance(point)
            if distance>5:continue
            path=lane.baseline_path.discrete_path
            nearest=min(path,key=lambda p:(p.x-goal.x)**2+(p.y-goal.y)**2)
            angle=abs(np.arctan2(np.sin(nearest.heading-goal.heading),np.cos(nearest.heading-goal.heading)))
            if angle>.8:continue
            candidates.append((distance,float(np.hypot(nearest.x-goal.x,nearest.y-goal.y)),str(uid)))
        if not candidates:return
        self.goal_id=min(candidates)[-1]
        reverse={str(k):[] for k in lanes};groups={}
        for uid,lane in lanes.items():
            uid=str(uid)
            for following in lane.outgoing_edges:
                if str(following.id) in reverse:reverse[str(following.id)].append((uid,0))
            if isinstance(lane,Lane):groups.setdefault(str(lane.get_roadblock_id()),[]).append(lane)
        for group in groups.values():
            group=sorted(group,key=lambda lane:int(lane.index))
            for left,right in zip(group,group[1:]):
                reverse[str(left.id)].append((str(right.id),1));reverse[str(right.id)].append((str(left.id),1))
        self.cost={self.goal_id:0};queue=[(0,self.goal_id)]
        while queue:
            distance,uid=heapq.heappop(queue)
            if distance!=self.cost[uid]:continue
            for previous,weight in reverse[uid]:
                new=distance+weight
                if new<self.cost.get(previous,float('inf')):
                    self.cost[previous]=new;heapq.heappush(queue,(new,previous))
    def current_cost(self,base,ego):
        lane=base._get_starting_lane(ego)
        return self.cost.get(str(lane.id))
    def reward(self,base,ego,states,current):
        if current is None:return np.zeros(len(states))
        rewards=[]
        vp=ego.car_footprint.vehicle_parameters
        for state in states[:,-1]:
            center=state[:2]+vp.rear_axle_to_center*np.array([np.cos(state[2]),np.sin(state[2])])
            tokens=base._drivable_area_map.intersects(Point(*center))
            costs=[self.cost[str(uid)] for uid in tokens if str(uid) in self.cost]
            future=min(costs) if costs else current+1
            rewards.append(np.clip(current-future,0,1))
        return np.array(rewards)
