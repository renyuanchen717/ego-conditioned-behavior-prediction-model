"""Fine-tune the deployed M2I relation architecture on labelled mixed pairs."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from early_stop import decision, finish, previous_scores

# The already-running shell invokes this file once per scheduled epoch.
# Skip completed pairs before importing torch or touching the GPU.
if __name__ == '__main__' and len(sys.argv) == 3 and sys.argv[1] in ('pair_vp', 'pair_vc'):
    completion = Path(__file__).resolve().parent / sys.argv[1] / 'completion.json'
    if completion.is_file():
        sys.exit(0)

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn import functional as F

sys.path.insert(0, os.environ.get('WOMD_CACHE_CODE', str(Path.home() / 'womd_interaction_work')))
from features import roadgraph
from prepare import OUT, SOURCE, Scenario
sys.path.insert(0, str(Path(os.environ['ECP_ROOT']) / 'planners/rtvg'))
from m2i_live import RelationPredictor, utils


class Pairs(Dataset):
    def __init__(self, rows, args):
        self.rows = rows
        self.encoder = SimpleNamespace(args=args)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with (SOURCE / row['shard']).open('rb') as stream:
            stream.seek(row['offset'])
            scene = Scenario.FromString(stream.read(row['length']))
        assert scene.scenario_id == row['scene']
        by_id = {t.id: t for t in scene.tracks}
        pair = row['pair']
        anchor = row.get('anchor', 10)
        start = anchor - 10
        if start < 0 or any(len(by_id[u].states) <= anchor or
                            not all(s.valid for s in by_id[u].states[start:anchor + 1]) for u in pair):
            return None
        tracks = [by_id[u] for u in pair] + [t for t in scene.tracks if t.id not in pair and t.states[anchor].valid]
        trajectory = np.zeros((len(tracks), 91, 7), np.float32)
        valid = np.zeros((len(tracks), 91), np.int32)
        for idx, track in enumerate(tracks):
            for j, s in enumerate(track.states[start:anchor + 1]):
                if s.valid:
                    trajectory[idx,j] = s.center_x, s.center_y, s.length, s.width, s.heading, s.velocity_x, s.velocity_y
                    valid[idx,j] = 1
        types = np.array([t.object_type for t in tracks], np.int32)
        roads = roadgraph(scene)
        near = np.square(roads['roadgraph_samples/xyz'][:,:2] - trajectory[0,10,:2]).sum(1) <= 111**2
        local = {k: v[near] if k.startswith('roadgraph') else v for k,v in roads.items()}
        _, inverse = np.unique(local['roadgraph_samples/id'], return_inverse=True)
        if not inverse.size or inverse.max() >= 1000 or np.bincount(inverse).max() >= 2500:
            return None
        local['roadgraph_samples/id'] = inverse.astype(np.int32)
        mapping = RelationPredictor.encode(self.encoder, trajectory, valid, types, local)
        if len(mapping['polyline_spans']) <= mapping['map_start_polyline_idx']:
            return None
        return mapping, row['label']


def collate(rows):
    return [row for row in rows if row is not None]


def logits(router, mappings):
    model = router.model
    elements, _ = model.forward_encode_sub_graph(mappings, [m['matrix'] for m in mappings],
        [m['polyline_spans'] for m in mappings], router.device, len(mappings))
    inputs, lengths = utils.merge_tensors(elements, device=router.device)
    mask = inputs.new_zeros(len(mappings), max(lengths), max(lengths))
    for i,n in enumerate(lengths):
        mask[i,:n,:n] = 1
    hidden = model.global_graph(inputs, mask, mappings)
    return model.decoder.relation_decoder(hidden[:,:2].reshape(len(mappings), -1))


def save(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state, tmp)
    tmp.replace(path)


def load_rows(split, group):
    with (OUT / (split + '.jsonl')).open() as stream:
        return [r for r in map(json.loads, stream) if r['group'] == group]


def run_epoch(router, rows, optimizer, seed):
    train = optimizer is not None
    router.model.train(train)
    loader = DataLoader(Pairs(rows, router.args), batch_size=8, shuffle=train, num_workers=4,
                        generator=torch.Generator().manual_seed(seed), collate_fn=collate, prefetch_factor=1)
    confusion = torch.zeros(3, 3, dtype=torch.long)
    used = 0
    for batch in loader:
        if not batch:
            continue
        mappings, labels = zip(*batch)
        truth = torch.tensor(labels, device=router.device)
        with torch.set_grad_enabled(train):
            predictions = logits(router, list(mappings))
            loss = F.cross_entropy(predictions, truth)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite relation loss')
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(router.model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
        confusion += torch.bincount((3 * truth + predictions.detach().argmax(-1)).cpu(), minlength=9).reshape(3,3)
        used += len(batch)
        if train and (used <= 8 or used % 2000 < len(batch)):
            print(f'train rows={used}/{len(rows)} loss={loss.item():.4f}', flush=True)
    if not confusion.sum(1).all():
        raise ValueError(f'Missing class: {confusion}')
    f1 = 2 * confusion.diag() / (confusion.sum(0) + confusion.sum(1))
    return dict(macro_f1=f1.mean().item(), confusion=confusion.tolist(), used=used, skipped=len(rows)-used)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pair', choices=['pair_vp', 'pair_vc'])
    parser.add_argument('epoch', type=int)
    parser.add_argument('--check', action='store_true')
    opts = parser.parse_args()
    group = 2 if opts.pair == 'pair_vp' else 3
    torch.manual_seed(3407 + opts.epoch)
    router = RelationPredictor(os.environ['M2I_CHECKPOINT'], device='cpu' if opts.check else 'cuda')
    router.args.other_params = [opts.pair if key == 'pair_vv' else key for key in router.args.other_params]
    validation = load_rows('validation', group)
    if opts.check:
        sample = next(x for x in Pairs(validation[:64], router.args) if x is not None)
        mapping, label = sample
        with torch.no_grad():
            scores = logits(router, [mapping])
            np.testing.assert_allclose(scores.softmax(-1).numpy(), router.probabilities([mapping]), atol=1e-6)
        router.model.requires_grad_(True).train()
        loss = F.cross_entropy(logits(router, [mapping, mapping]), torch.tensor([label, label]))
        loss.backward()
        grad = next(router.model.decoder.relation_decoder.parameters()).grad
        if grad is None or not torch.isfinite(grad).all() or grad.abs().max() == 0:
            raise ValueError('Invalid relation head gradient')
        print(opts.pair, 'CPU forward and backward verified; no optimizer step', label, scores.tolist())
        return
    dest = OUT / opts.pair
    dest.mkdir(exist_ok=True)
    last = dest / 'last.pt'
    router.model.requires_grad_(True)
    optimizer = torch.optim.Adam(router.model.parameters(), lr=1e-4)
    scores = []
    best = -1.
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        scores = previous_scores(OUT, opts.pair, state)
        result = decision(scores)
        if result:
            finish(dest, result)
            return
        if state['epoch'] >= opts.epoch:
            return
        if state['epoch'] + 1 != opts.epoch:
            raise ValueError('Unexpected epoch')
        router.model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        best = state['best']
    elif opts.epoch != 1:
        raise ValueError('Missing previous checkpoint')
    for param_group in optimizer.param_groups:
        param_group['lr'] = 1e-4 * .3 ** ((opts.epoch - 1) // 5)
    train = run_epoch(router, load_rows('training', group), optimizer, 3407 + opts.epoch)
    val = run_epoch(router, validation, None, 3407)
    score = val['macro_f1']
    if score > best:
        best = score
        save(dest / 'best.pt', router.model.state_dict())
    scores.append(score)
    save(last, dict(model=router.model.state_dict(), optimizer=optimizer.state_dict(),
                    best=best, epoch=opts.epoch, validation_scores=scores))
    print(json.dumps(dict(pair=opts.pair, epoch=opts.epoch, train=train, val=val)), flush=True)
    result = decision(scores)
    if result:
        finish(dest, result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
