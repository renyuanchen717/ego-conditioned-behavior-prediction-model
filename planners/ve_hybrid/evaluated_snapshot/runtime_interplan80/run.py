import bootstrap,os,sys
from pathlib import Path
sys.path.insert(0,os.environ['INTERPLAN_ROOT'])
os.environ.setdefault('NUPLAN_EXP_ROOT',os.environ['VE_OUTPUT'])
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
ConfigStore.instance().store(group='planner',name='ve_hybrid',node={'ve_hybrid':{'_target_':'planner.VEHybridPlanner','_convert_':'all','horizon_seconds':8.0,'sampling_time':0.1}})
import interplan.planning.script.run_simulation as runner
original=runner.run_simulation
def checked(cfg,**kwargs):
 assert 'NuPlanModifiedScenarioBuilder' in cfg.scenario_builder._target_
 (Path(os.environ['VE_OUTPUT'])/'effective_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
 return original(cfg,**kwargs)
runner.run_simulation=checked
runner.main()
