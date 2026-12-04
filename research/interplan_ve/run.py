"""Register only the experimental planner; compose the official InterPlan config."""
import os, sys
from pathlib import Path
import bootstrap
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
import interplan.planning.script.run_simulation as runner
repo=Path(os.environ['ECP_ROOT'])
sys.path[:0]=[str(Path(__file__).resolve().parent),os.path.join(os.environ['VE_WORK'],'backend'),
             str(repo/'planners/ve_hybrid/evaluated_snapshot/runtime_interplan80'),
             str(repo/'planners/ve_hybrid/runtime'),str(repo/'research'),str(repo/'third_party/tuplan_garage')]
# Keep the portable prediction input adapter when importing the historical planner.
import importlib.util
spec=importlib.util.spec_from_file_location('ve_predictor',repo/'planners/ve_hybrid/runtime/ve_predictor.py')
mod=importlib.util.module_from_spec(spec);sys.modules['ve_predictor']=mod;spec.loader.exec_module(mod)
ConfigStore.instance().store(group='planner',name='ve_hybrid',node={'ve_hybrid':{'_target_':'portfolio.VERoutePortfolio','_convert_':'all'}})
simulate=runner.run_simulation
def checked(cfg,**kwargs):
    assert cfg.seed==3407 and 'NuPlanModifiedScenarioBuilder' in cfg.scenario_builder._target_
    assert 'idm_modified_agents.IDMAgents' in cfg.observation._target_
    assert 'TwoStageController' in cfg.ego_controller._target_
    (Path(os.environ['VE_OUTPUT'])/'effective_config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
    return simulate(cfg,**kwargs)
runner.run_simulation=checked
if os.environ.get('VE_SUB200_AUDIT'):
    from sub200_audit import install
    install()
runner.main()
