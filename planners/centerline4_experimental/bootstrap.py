import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
OUTPUT=Path(os.environ['RAD_OUTPUT']);OUTPUT.mkdir(parents=True,exist_ok=True)
for p in [REPO/'src',REPO/'runtime',REPO/'third_party/pdm_prediction',ROOT/'vendor_pdm',Path(os.environ['NDPNET_ROOT']),ROOT]:sys.path.insert(0,str(p))
