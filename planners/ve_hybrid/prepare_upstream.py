"""Download pinned external build dependencies, then overlay the evaluated core."""
import subprocess, shutil
from pathlib import Path
r=Path(__file__).resolve().parent
up=r/'upstream'
if not up.exists():
    subprocess.run(['git','clone','https://github.com/SII-BoluoMonster/VecQMDP.git',str(up)],check=True)
subprocess.run(['git','-C',str(up),'checkout','1bad54337e05f6e39c0227f7257b430d62ca3b38'],check=True)
subprocess.run(['git','-C',str(up),'submodule','update','--init','--recursive'],check=True)
assert (up/'external').is_dir()
shutil.copytree(up/'external',r/'source/external',dirs_exist_ok=True)
print('Pinned external dependencies prepared; build source/ using CMake.')
