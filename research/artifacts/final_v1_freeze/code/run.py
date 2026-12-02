import os,sys,collections,collections.abc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap
import numpy as np
np.bool=np.bool_
collections.Generator=collections.abc.Generator
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
ConfigStore.instance().store(group='planner',name='research',node={'research':{'_target_':'research_planner.ResearchPlanner','_convert_':'all'}})
if os.environ['BENCHMARK'].startswith('interplan'):
 import interplan.planning.script.run_simulation as runner
else:
 import nuplan.planning.script.run_simulation as runner
original=runner.run_simulation
def checked(cfg,**kwargs):
 if os.environ.get('RESEARCH_SCENARIO_SPEC'):
  assert os.environ['BENCHMARK']=='interplan_dev'
  import json
  from omegaconf import open_dict
  with open_dict(cfg.scenario_filter.modifications):
   cfg.scenario_filter.modifications.modification_details_dictionary=json.loads(Path(os.environ['RESEARCH_SCENARIO_SPEC']).read_text())
 builder=cfg.scenario_builder._target_
 if os.environ['BENCHMARK'].startswith('interplan'):
  assert 'NuPlanModifiedScenarioBuilder' in builder
  assert 'idm_modified_agents.IDMAgents' in cfg.observation._target_
 else:assert 'IDMAgents' in cfg.observation._target_
 assert 'TwoStageController' in cfg.ego_controller._target_
 (bootstrap.OUTPUT/'effective_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
 return original(cfg,**kwargs)
runner.run_simulation=checked
runner.main()
