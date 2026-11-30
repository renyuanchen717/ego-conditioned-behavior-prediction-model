import numpy as np
WEIGHTS=np.array([.25,.25,.5]) # Stress-channel utility weights, not calibrated joint probabilities.

def select(scores,collision,ttc,geometry,switch=None):
 eligible=geometry&(collision>2.).all(-1)&(ttc>2.).all(-1)
 utility=scores@WEIGHTS-(np.zeros(len(scores)) if switch is None else switch)
 if eligible.any():chosen=int(np.argmax(np.where(eligible,utility,-np.inf)))
 else:
  # Safety-first fallback; avoid arbitrary index zero when all PDM scores vanish.
  chosen=max(range(len(scores)),key=lambda i:(bool(geometry[i]),float(min(collision[i].min(),2.)),float(min(ttc[i].min(),2.)),float(scores[i,0]),float(utility[i])))
 return chosen,eligible,utility

def contingency_select(selected,groups,metrics,signatures):
 # Receding-horizon heuristic: identical 1.5s executed prefixes; suffixes are reconsidered next step.
 # Stress worlds are not joint probability modes. Only distinguish worlds when their predicted
 # observations at the prefix endpoint are separated; otherwise require one common suffix.
 best=float(metrics['utility'][selected]);report=dict(groups=[],selected_group=None)
 for group in groups:
  root=group[0];sig=signatures[root];clusters=[]
  for k in range(3):
   destination=None
   for c in clusters:
    if not sig.size or all(np.linalg.norm(sig[k]-sig[j],axis=-1).max(initial=0)<1.5 for j in c):destination=c;break
   if destination is None:clusters.append([k])
   else:destination.append(k)
  value=0.;branches=[];valid=True
  for cluster in clusters:
   eligible=[j for j in group if metrics['geometry'][j] and (metrics['collision'][j,cluster]>2.).all() and (metrics['ttc'][j,cluster]>2.).all()]
   if not eligible:valid=False;break
   j=max(eligible,key=lambda j:float(metrics['scores'][j,cluster]@WEIGHTS[cluster]));value+=float(metrics['scores'][j,cluster]@WEIGHTS[cluster]);branches.append(j)
  report['groups'].append(dict(members=[int(i) for i in group],observation_clusters=clusters,branch_by_cluster=[int(i) for i in branches],feasible=valid,value=value))
  if valid and value>best+.01:
   # Conservative common prefix must itself avoid infractions under every channel.
   if (metrics['collision'][root]>1.5).all() and (metrics['ttc'][root]>1.5).all():
    selected=root;best=value;report['selected_group']=int(root)
 return selected,report
