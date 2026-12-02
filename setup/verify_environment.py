"""Check the installed ECP stack without weights, datasets, or a GPU allocation."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

import torch

root = Path(__file__).resolve().parents[1]
for name in (
    'numpy', 'scipy', 'shapely', 'pandas', 'pyarrow', 'hydra', 'omegaconf',
    'matplotlib', 'PIL', 'msgpack', 'torchvision', 'torchaudio',
    'torch_geometric', 'torch_scatter', 'torch_cluster', 'torch_sparse',
    'torch_spline_conv', 'pytorch_lightning', 'fiona', 'geopandas',
    'rasterio', 'pyogrio', 'ray', 'nuplan', 'interplan', 'erd6',
    'tuplan_garage', 'utils_cython',
):
    importlib.import_module(name)
    print(f'OK: {name}', flush=True)

from torch_scatter import scatter
from torch_cluster import radius_graph

assert torch.equal(scatter(torch.tensor([1., 2., 3.]), torch.tensor([0, 0, 1])),
                   torch.tensor([3., 3.]))
assert radius_graph(torch.tensor([[0., 0.], [1., 0.]]), r=2.).shape == (2, 2)
print('OK: CPU scatter and radius_graph operations', flush=True)
for namespace in ('torch_scatter', 'torch_cluster', 'torch_sparse', 'torch_spline_conv'):
    cuda_version = getattr(torch.ops, namespace).cuda_version()
    assert cuda_version > 0, f'{namespace} was built without CUDA'
    print(f'OK: {namespace} CUDA build {cuda_version}', flush=True)

for variant in ('rtv', 'rtvg', 'centerline4_experimental'):
    env = dict(os.environ)
    env['RAD_OUTPUT'] = str(root / 'outputs' / 'dependency_check' / variant)
    env['PYTHONPATH'] = str(root / 'planners' / variant) + os.pathsep + env.get('PYTHONPATH', '')
    subprocess.run([sys.executable, '-c', 'import environment, bootstrap, planner'],
                   env=env, cwd=root, check=True)
    print(f'OK: {variant} planner import', flush=True)

print(f'PyTorch {torch.__version__}; CUDA build {torch.version.cuda}; '
      f'GPU accessible: {torch.cuda.is_available()}', flush=True)
if torch.cuda.is_available():
    from torch_scatter import scatter as gpu_scatter
    result = gpu_scatter(torch.tensor([1., 2., 3.], device='cuda'),
                         torch.tensor([0, 0, 1], device='cuda'))
    assert torch.equal(result.cpu(), torch.tensor([3., 3.]))
    assert radius_graph(torch.tensor([[0., 0.], [1., 0.]], device='cuda'), r=2.).shape == (2, 2)
    print('OK: CUDA scatter and radius_graph operations', flush=True)
