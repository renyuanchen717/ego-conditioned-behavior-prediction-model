import csv
import json
import os
import pickle
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from waymo_open_dataset.protos.scenario_pb2 import Scenario

ROOT = Path(os.environ["SCRATCH"]) / "projects/WOMD/v1.3.1/uncompressed/scenario"
K = (0.5, 0.75, 1., 1.25, 1.5)


def records(path):
    with path.open("rb") as stream:
        while header := stream.read(12):
            size, _ = struct.unpack("<QI", header)
            payload = stream.read(size)
            if len(payload) != size or len(stream.read(4)) != 4:
                raise IOError(f"Truncated TFRecord in {path}")
            yield payload


def future(track, start):
    return np.asarray([(i, s.center_x, s.center_y, s.width)
                       for i, s in enumerate(track.states[start:start+80])
                       if s.valid and np.isfinite(s.center_x) and np.isfinite(s.center_y)],
                      dtype=float).reshape(-1, 4)


def geometry(ego, agent):
    if not len(ego) or not len(agent):
        return None
    dist = cdist(ego[:, 1:3], agent[:, 1:3], "sqeuclidean")
    i = dist.min(1).argmin()
    j = dist.min(0).argmin()
    w = np.array([ego[i, 3], agent[j, 3]])
    if not np.isfinite(w).all() or np.any(w <= 0):
        return None
    return np.sqrt(dist.min()) / w.mean(), int(ego[i, 0]), int(agent[j, 0])


def shard(path):
    split = path.parent.name.split("_")[0]
    labels = LABELS[split]
    counts = Counter()
    rows = []
    for payload in records(path):
        s = Scenario.FromString(payload)
        counts["total"] += 1
        label = labels.get(s.scenario_id)
        if label is None:
            continue
        counts["matched_scene"] += 1
        ego = s.tracks[s.sdc_track_index]
        pair = set(s.objects_of_interest)
        if len(pair) != 2 or ego.id not in pair:
            continue
        first, second, relation, group = map(int, label)
        if relation != 2 and pair != {first, second}:
            counts["id_mismatch"] += 1
            continue
        a = next(t for t in s.tracks if t.id in pair and t.id != ego.id)
        result = geometry(future(ego, s.current_time_index+1), future(a, s.current_time_index+1))
        if result is None:
            counts["unscorable"] += 1
            continue
        ratio, t1, t2 = result
        rows.append((s.scenario_id, ego.id, a.id, a.object_type, int(relation != 2 and first == ego.id), ratio, t1, t2))
    return split, counts, rows


def metrics(rows, k):
    tp = fp = fn = 0
    for _, _, _, _, truth, ratio, t1, t2 in rows:
        pred = ratio <= k and t1 <= t2
        tp += int(pred and truth)
        fp += int(pred and not truth)
        fn += int(not pred and truth)
    return dict(n=len(rows), tp=tp, fp=fp, fn=fn, precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn))


if __name__ == "__main__":
    LABELS = {s: pickle.load(open(f"/tmp/m2i-{s}.pickle","rb")) for s in ("training","validation")}
    tasks = sorted((ROOT/"training").glob("*.tfrecord-*")) + sorted((ROOT/"validation_interactive").glob("*.tfrecord-*"))
    counts = {s: Counter() for s in LABELS}
    combined = {s: [] for s in LABELS}
    with ProcessPoolExecutor(max_workers=28) as pool:
        for n,(split,c,rows) in enumerate(pool.map(shard,tasks),1):
            counts[split].update(c)
            combined[split].extend(rows)
            if n%25==0:
                print(n,len(tasks),counts,flush=True)
    for split, rows in combined.items():
        with open(f"{split}_calibration.csv","w") as f:
            writer=csv.writer(f)
            writer.writerow(("scenario","ego","other","type","truth","distance_over_halfwidth_sum","ego_time","other_time"))
            writer.writerows(rows)
    scores = {s:{group:{k:metrics([r for r in rows if group=="all" or r[3]==group],k) for k in K}
                 for group in ("all",1,2,3)} for s,rows in combined.items()}
    if not all(combined.values()):
        raise ValueError(f"No aligned ego pairs: {counts}")
    chosen=max(K,key=lambda k:(scores["training"]["all"][k]["f1"],-abs(k-1)))
    Path("calibration.json").write_text(json.dumps(dict(counts=counts,scores=scores,chosen_k=chosen),indent=2))
