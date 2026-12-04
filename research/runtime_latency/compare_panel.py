import json,sys,collections
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def rows(label,t,file): return list(map(json.loads,(root/label/t/(file+".jsonl")).read_text().splitlines()))
tokens=sorted(x.name for x in (root/"exact-checked-record").iterdir())
for tag in ["exact-step-frozen","exact-checked-production","exact-combined-fresh"]:
 vals=[];stages=collections.defaultdict(list)
 for t in tokens:
  vals.extend(x["seconds"] for x in rows(tag,t,"end_to_end")[3:])
  for x in rows(tag,t,"steps")[3:]:
   for k,v in x["timing"].items(): stages[k].append(v)
 print(tag,len(vals),np.round(1000*np.array([np.mean(vals),*np.percentile(vals,[50,95,99])]),1),sorted([(k,round(np.mean(v)*1000)) for k,v in stages.items()],key=lambda x:-x[1])[:4])
def rank(x): return sorted(range(len(x)),key=lambda i:-x[i])
for control,tag in [("exact-step-frozen","exact-combined-fresh"),("exact-checked-record","exact-combined-paired"),("exact-checked-record","exact-combined-repeat"),("exact-strict-record","exact-strict-replay")]:
 if not (root/tag/tokens[-1]/"complete.json").exists():continue
 bad=collections.Counter(); n=0; capture=collections.Counter(); files=0
 for t in tokens:
  for x,y in zip(rows(control,t,"steps"),rows(tag,t,"steps"),strict=True):
   n+=1
   for k in x:
    if k not in ("timing","total_s","gpu_memory_mib","lattice_diagnostic") and x[k]!=y[k]: bad[k]+=1
   for k in ["scores","cv_scores"]:
    if rank(x[k])!=rank(y[k]):bad[k+"_ranking"]+=1
  for x,y in zip(rows(control,t,"end_to_end"),rows(tag,t,"end_to_end"),strict=True):
   for k in ("trajectory","full_digest"):
    if k in x and x[k]!=y[k]:bad[k]+=1
  for p in (root/control/t).glob("replay_step_*.npz"):
   files+=1
   with np.load(p) as a,np.load(root/tag/t/p.name) as b:
    for k in a.files:
     if a[k].shape!=b[k].shape or a[k].dtype!=b[k].dtype or a[k].tobytes()!=b[k].tobytes():capture[k]+=1
 print(control,tag,"steps",n,"mismatches",dict(bad),"captures",files,dict(capture))

