import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
for p in [REPO/'third_party/tuplan_garage',Path(os.environ['NUPLAN_DEVKIT_ROOT']),Path(os.environ['INTERPLAN_ROOT'])]:
 sys.path.insert(0,str(p))
import numpy as np
if 'bool' not in np.__dict__:np.bool=np.bool_
