import bootstrap,os,sys,importlib.util
from pathlib import Path
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
ConfigStore.instance().store(group='planner',name='ve_hybrid',node={'ve_hybrid':{'_target_':'planner.VEHybridPlanner','_convert_':'all','horizon_seconds':8.0,'sampling_time':0.1}})
p='/home/rc55937/BeTop_nuplan_finetuning/planning/run_simulation.py'
spec=importlib.util.spec_from_file_location('ve_nuplan_runner',p);runner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=runner;spec.loader.exec_module(runner)
import hydra
@hydra.main(config_path='/home/rc55937/BeTop_nuplan_finetuning/planning/config',config_name='default_simulation',version_base=None)
def main(cfg):
 assert 'NuPlanScenarioBuilder' in cfg.scenario_builder._target_
 assert 'IDMAgents' in cfg.observation._target_
 (Path(os.environ['VE_OUTPUT'])/'effective_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
 return runner.run_simulation(cfg)
main()
