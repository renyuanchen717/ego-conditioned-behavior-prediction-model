import torch
import torch.distributed as dist
import hashlib
from pathlib import Path
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Stats:
    def __init__(self, device):
        self.device, self.values = device, {}

    def add(self, name, value, mask, types=None):
        masks = [('micro', mask)] if types is None else [('micro', mask)] + [(f'class_{c}', mask & (types == c)) for c in (1, 2, 3)]
        for scope, m in masks:
            key = f'{scope}/{name}'
            v = torch.stack([value.masked_fill(~m, 0.).double().sum(), m.double().sum()])
            if key not in self.values:
                self.values[key] = torch.zeros(2, dtype=torch.float64, device=self.device)
            self.values[key] += v

    def finish(self, distributed=True):
        keys = sorted(self.values)
        array = torch.stack([self.values[k] for k in keys])
        if distributed:
            dist.all_reduce(array)
        report = {}
        for key, (total, count) in zip(keys, array.cpu().tolist()):
            report[key] = {'mean': total/count if count else None, 'count': int(count)}
        for key in list(report):
            if not key.startswith('class_1/'):
                continue
            suffix = key.split('/', 1)[1]
            vals = [report[f'class_{c}/{suffix}']['mean'] for c in (1, 2, 3)]
            vals = [v for v in vals if v is not None]
            report[f'class_macro/{suffix}'] = {'mean': sum(vals)/len(vals) if vals else None}
        return report


def prediction_stats(stats, name, predictions, probabilities, gt, valid, types):
    distance = (predictions-gt[:, :, None]).norm(dim=-1)
    index = probabilities.argmax(-1)
    for h in (3, 5, 8):
        n = h*10
        mask = valid[..., :n]
        ade = distance[..., :n].masked_fill(~mask[:, :, None], 0.).sum(-1)/mask.sum(-1).clamp_min(1)[..., None]
        fde = distance[..., n-1]
        stats.add(f'{name}/{h}s/minADE', ade.amin(-1), mask.any(-1), types)
        stats.add(f'{name}/{h}s/minFDE', fde.amin(-1), mask[..., -1], types)
        stats.add(f'{name}/{h}s/top1ADE', ade.gather(-1, index[..., None]).squeeze(-1), mask.any(-1), types)
        stats.add(f'{name}/{h}s/top1FDE', fde.gather(-1, index[..., None]).squeeze(-1), mask[..., -1], types)


