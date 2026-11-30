from pathlib import Path
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import get_drivable_area_map
class PDMNative:
 def __init__(self,init,sampling):
  self.base=instantiate(OmegaConf.load(Path(__file__).parent/'planner.yaml').pdm_closed_planner);self.base.initialize(init);self.api=init.map_api;self.simulator=PDMSimulator(sampling)
 def generate(self,ego,observation,lights):
  b=self.base
  if b._iteration==0:b._route_roadblock_correction(ego)
  b._drivable_area_map=get_drivable_area_map(self.api,ego,b._map_radius)
  b._observation.update(ego,observation,lights,b._route_lane_dict);b._update_proposal_manager(ego)
  prefix=b._generator.generate_proposals(ego,b._observation,b._proposal_manager).copy();assert len(prefix)==15
  times=list(b._generator._time_point_list)
  for i in range(15):
   b._generator._time_point_list=list(times);b._generator.generate_trajectory(i)
  raw=b._generator._state_array.copy();np.testing.assert_array_equal(raw[:,:41],prefix[:,:41])
  tracked=self.simulator.simulate_proposals(raw,ego);b._iteration+=1
  b._drivable_area_map=get_drivable_area_map(self.api,ego,150)
  return dict(raw=raw,tracked=tracked,metadata=[dict(candidate_id=f'pdm_{i:02d}',source='official_PDMClosed') for i in range(15)],idm_count=15,vocabulary_count=0)
