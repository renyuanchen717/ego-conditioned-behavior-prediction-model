import os,sys
from pathlib import Path
REPO=Path(os.environ.get('RESEARCH_REPO',Path(__file__).resolve().parents[1]))
OUTPUT=Path(os.environ['RAD_OUTPUT']);OUTPUT.mkdir(parents=True,exist_ok=True)
for p in [REPO/'src',REPO/'runtime',REPO/'planners/rtvg',REPO/'third_party/tuplan_garage',Path(os.environ['NDPNET_ROOT'])]:
 sys.path.insert(0,str(p))
