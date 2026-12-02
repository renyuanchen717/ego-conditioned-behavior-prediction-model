import os,sys,collections,collections.abc
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=Path('/mnt/d/nuPlan/dm2i_release_staging')
OUTPUT=Path(os.environ.get('VE_OUTPUT','/mnt/d/nuPlan/VE_hybrid/checks'))
paths=['/home/rc55937/BeTop_nuplan_finetuning/nuplan-devkit','/home/rc55937/BeTop_nuplan_finetuning/deps','/mnt/d/nuPlan/FlowPlanner_C0_benchmark/deps','/mnt/d/nuPlan/FlowPlanner_C0_benchmark/interplan335_official/deps','/mnt/d/nuPlan/rad_paper_candidates/evaluation_r1/model_src','/mnt/d/nuPlan/rad_paper_candidates/evaluation_r1/runtime','/mnt/d/nuPlan/rad_paper_candidates/pdm_endpnet_RTV_G_test14hard_r1','/mnt/d/nuPlan/NDPNet','/mnt/d/nuPlan/VE_hybrid/source',str(ROOT)]
for p in paths:sys.path.insert(0,p)
if not hasattr(collections,'Generator'):collections.Generator=collections.abc.Generator
import numpy as np
if 'bool' not in np.__dict__:np.bool=np.bool_
