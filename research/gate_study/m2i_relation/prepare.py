"""Index labelled WOMD Scenario payloads for M2I mixed-pair training."""
import json
import os
import pickle
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from waymo_open_dataset.protos.scenario_pb2 import Scenario

OUT = Path(__file__).resolve().parent
SOURCE = Path(json.loads((OUT.parent / 'dataset.json').read_text())['root'])


def scan(path):
    split = 'training' if path.parent.name == 'training' else 'validation'
    labels = LABELS[split]
    rows = []
    reasons = Counter()
    with path.open('rb') as stream:
        while header := stream.read(12):
            size, _ = struct.unpack('<QI', header)
            offset = stream.tell()
            data = stream.read(size)
            if len(data) != size or len(stream.read(4)) != 4:
                raise IOError(path)
            scenario = Scenario.FromString(data)
            scene = scenario.scenario_id
            if scene not in labels:
                continue
            first, second, label, group = map(int, labels[scene])
            pair = sorted(scenario.objects_of_interest)
            tracks = {t.id: t for t in scenario.tracks}
            if len(pair) != 2 or not set(pair) <= tracks.keys():
                reasons['missing_pair'] += 1
                continue
            if sorted(tracks[u].object_type for u in pair) != [1, group]:
                reasons['type_mismatch'] += 1
                continue
            if label != 2 and (label not in (0, 1) or [first, second] != [pair[label], pair[1-label]]):
                reasons['direction_mismatch'] += 1
                continue
            if scenario.current_time_index != 10 or not all(all(s.valid for s in tracks[u].states[:11]) for u in pair):
                reasons['history'] += 1
                continue
            rows.append(dict(scene=scene, shard=str(path.relative_to(SOURCE)), offset=offset, length=size,
                             pair=pair, label=label, group=group))
    return rows, reasons


if __name__ == '__main__':
    heldout = {json.loads(line)['scene'] for split in ('val', 'test')
               for line in (OUT.parent / (split + '.jsonl')).open()}
    LABELS = {}
    for split in ('validation', 'training'):
        with (OUT / (split + '.pickle')).open('rb') as stream:
            raw = pickle.load(stream)
        if split == 'validation':
            validation_ids = set(raw)
        excluded = heldout | validation_ids if split == 'training' else {
            json.loads(line)['scene'] for line in (OUT.parent / 'test.jsonl').open()}
        LABELS[split] = {s: r for s, r in raw.items() if r[3] in (2, 3) and s not in excluded}
    for split, folder in [('validation', 'validation_interactive'), ('training', 'training')]:
        seen = set()
        counts = Counter()
        reasons = Counter()
        dest = OUT / (split + '.jsonl')
        with dest.with_suffix('.partial').open('w') as stream, ProcessPoolExecutor(max_workers=4) as pool:
            for rows, dropped in pool.map(scan, sorted((SOURCE / folder).glob('*.tfrecord-*'))):
                reasons.update(dropped)
                for row in rows:
                    if row['scene'] in seen:
                        continue
                    seen.add(row['scene'])
                    counts[row['group'], row['label']] += 1
                    stream.write(json.dumps(row) + '\n')
        if not all(counts[group, label] for group in (2, 3) for label in range(3)):
            raise ValueError(f'{split}: incomplete class coverage {counts}')
        dest.with_suffix('.partial').replace(dest)
        print(split, 'counts', counts, 'excluded after matching', reasons, flush=True)
