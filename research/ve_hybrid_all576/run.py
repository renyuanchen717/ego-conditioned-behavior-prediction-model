import os,sys,collections,collections.abc
from pathlib import Path
import numpy as np
np.bool=np.bool_
collections.Generator=collections.abc.Generator
import bootstrap
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
repo=bootstrap.REPO
ve=repo/'planners/ve_hybrid'
sys.path[:0]=[str(repo/'research/interplan_ve'),str(ve/'runtime'),str(ve/'evaluated_snapshot/runtime_interplan80')]
# Use the published InterPlan route adapter for both benchmarks.
sys.path.remove(str(ve/'runtime'))
sys.path.insert(0,str(ve/'runtime'))
import ve_predictor
sys.path.insert(0,str(ve/'evaluated_snapshot/runtime_interplan80'))
inter=os.environ['BENCHMARK']=='interplan80'
if inter:
    import interplan.planning.script.run_simulation as runner
else:
    import nuplan.planning.script.run_simulation as runner
ConfigStore.instance().store(group='planner',name='ve_hybrid',node={'ve_hybrid':{'_target_':'all_planner.All576','_convert_':'all'}})
simulate=runner.run_simulation
def checked(cfg,**kwargs):
    assert cfg.seed==3407 and 'TwoStageController' in cfg.ego_controller._target_
    assert 'IDMAgents' in cfg.observation._target_
    if inter:assert 'NuPlanModifiedScenarioBuilder' in cfg.scenario_builder._target_ and 'idm_modified_agents' in cfg.observation._target_
    (bootstrap.OUTPUT/'effective_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
    return simulate(cfg,**kwargs)
runner.run_simulation=checked
runner.main()
