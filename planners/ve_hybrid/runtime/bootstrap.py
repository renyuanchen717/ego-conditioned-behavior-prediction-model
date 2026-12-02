import os, sys, collections, collections.abc
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
OUTPUT=Path(os.environ['VE_OUTPUT']); OUTPUT.mkdir(parents=True,exist_ok=True)
for p in [REPO/'src', REPO/'runtime', REPO/'third_party/pdm_prediction',
          REPO/'planners/rtvg/vendor_pdm', REPO/'planners/rtvg',
          Path(os.environ['NDPNET_ROOT']), ROOT.parent/'source', ROOT]:
    sys.path.insert(0,str(p))
if not hasattr(collections,'Generator'): collections.Generator=collections.abc.Generator
import numpy as np
if 'bool' not in np.__dict__: np.bool=np.bool_
