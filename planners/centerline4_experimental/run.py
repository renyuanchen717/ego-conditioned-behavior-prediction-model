import environment,bootstrap,os,collections,collections.abc
from pathlib import Path
if not hasattr(collections,'Generator'):collections.Generator=collections.abc.Generator
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
ConfigStore.instance().store(group='planner',name='pdm_conditional',node={'pdm_conditional':{'_target_':'planner.RADExperimentPlanner','_convert_':'all'}})
if os.environ['BENCHMARK']=='interplan80':
 import interplan.planning.script.run_simulation as runner
else:
 import nuplan.planning.script.run_simulation as runner
original=runner.run_simulation
def checked(cfg,**kwargs):
 builder=cfg.scenario_builder._target_
 if os.environ['BENCHMARK']=='interplan80':assert 'NuPlanModifiedScenarioBuilder' in builder
 else:
  assert 'NuPlanScenarioBuilder' in builder and 'Modified' not in builder
  assert 'IDMAgents' in cfg.observation._target_
 (bootstrap.OUTPUT/'effective_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
 return original(cfg,**kwargs)
runner.run_simulation=checked
runner.main()
