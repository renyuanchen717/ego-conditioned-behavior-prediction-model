import os
import json
import hashlib
import math
import struct
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from calibrate import ROOT, Scenario, geometry

OUT = ROOT.parents[3] / "WOMD_interaction"
K = json.loads(Path(__file__).with_name('calibration.json').read_text())['chosen_k']


def trajectory(track):
    return np.asarray([(i, s.center_x, s.center_y, s.width) for i,s in enumerate(track.states)
                       if s.valid and math.isfinite(s.center_x) and math.isfinite(s.center_y)],
                      dtype=float).reshape(-1, 4)


def qualifying(s, counts):
    ego = s.tracks[s.sdc_track_index]
    tracks = [(t, trajectory(t)) for t in s.tracks]
    ea = tracks[s.sdc_track_index][1]
    # Standard challenge records have a single official anchor. For an unanchored
    # 20s segment retain the earliest qualifying full 11+80-frame window.
    anchors = [s.current_time_index] if s.HasField("current_time_index") else range(10,len(s.timestamps_seconds)-80)
    for anchor in anchors:
        e = ea[(ea[:,0]>anchor)&(ea[:,0]<=anchor+80)]
        if not len(e):
            continue
        lo,hi = e[:,1:3].min(0),e[:,1:3].max(0)
        ew = e[:,3].max()
        reactors = []
        for t,a in tracks:
            if t.id == ego.id or not len(a):
                continue
            sub=a[(a[:,0]>anchor)&(a[:,0]<=anchor+80)]
            if not len(sub):
                continue
            bound=K*(ew+sub[:,3].max())/2
            if np.any((sub[:,1:3].min(0)-hi)>bound) or np.any((lo-sub[:,1:3].max(0))>bound):
                continue
            r=geometry(e,sub)
            if r is None:
                counts["pairs_missing_geometry"]+=1
                continue
            ratio,i,j=r
            if ratio<=K and i<=j:
                reactors.append([t.id,t.object_type,round(float(ratio),8),i,j])
        if reactors:
            return dict(scene=s.scenario_id,ego=ego.id,anchor=anchor,reactors=reactors)
    return None


def process(path):
    target=OUT/"index"/(path.name+".jsonl")
    audit=target.with_suffix(".counts")
    if audit.exists() and target.exists():
        return json.loads(audit.read_text())
    counts=Counter()
    tmp=target.with_suffix(".partial")
    with path.open("rb") as f,tmp.open("w") as dest:
        while header:=f.read(12):
            size,_=struct.unpack("<QI",header)
            offset=f.tell()
            payload=f.read(size)
            if len(payload)!=size or len(f.read(4))!=4:
                raise IOError(path)
            s=Scenario.FromString(payload)
            counts["scanned"]+=1
            if s.HasField("current_time_index") and len(s.timestamps_seconds)<=s.current_time_index+1:
                counts["no_future"]+=1
                continue
            row=qualifying(s,counts)
            if row:
                row.update(shard=str(path.relative_to(ROOT)),offset=offset,length=size)
                dest.write(json.dumps(row,separators=(",",":"))+"\n")
                counts["selected"]+=1
    tmp.replace(target)
    audit.write_text(json.dumps(counts))
    return counts


if __name__=="__main__":
    (OUT/"index").mkdir(exist_ok=True)
    tasks=[p for d in ("training","validation","validation_interactive","testing","testing_interactive","training_20s") for p in sorted((ROOT/d).glob("*.tfrecord-*"))]
    total=Counter()
    with ProcessPoolExecutor(max_workers=48) as pool:
        for i,c in enumerate(pool.map(process,tasks),1):
            total.update(c)
            if i%20==0: print(i,len(tasks),total,flush=True)
    # Duplicate IDs from interactive validation refer to the same raw scenario.
    unique={}
    for p in tasks:
        for line in (OUT/"index"/(p.name+".jsonl")).open():
            row=json.loads(line)
            if row["scene"] in unique:
                prev=unique[row["scene"]]
                prev.setdefault("alternate_records",[]).append({k:v for k,v in row.items() if k!="scene"})
                total["duplicate_selected_records"]+=1
            else: unique[row["scene"]]=row
    ids=sorted(unique,key=lambda s:hashlib.sha256(("3407:"+s).encode()).digest())
    a,b=round(.8*len(ids)),round(.9*len(ids))
    splits={}
    for name,keys in zip(("train","val","test"),(ids[:a],ids[a:b],ids[b:])):
        splits[name]=len(keys)
        with (OUT/(name+".jsonl")).open("w") as f:
            for sid in keys:f.write(json.dumps(unique[sid],separators=(",",":"))+"\n")
    (OUT/"dataset.json").write_text(json.dumps(dict(root=str(ROOT),counts=total,unique=len(ids),splits=splits,k=K,reactor_columns=["id","type","distance_over_halfwidth_sum","ego_frame","other_frame"],offset="protobuf payload, excluding TFRecord framing"),indent=2))
