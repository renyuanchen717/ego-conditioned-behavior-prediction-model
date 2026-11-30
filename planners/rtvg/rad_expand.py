from pathlib import Path
import numpy as np
from rad_topology import PaperRAD
from candidates import append

VOCAB=Path(__file__).resolve().parents[2]/'assets/vocabulary/vocabulary.npz'
class Expansion:
 def __init__(self,init,use_vocabulary):
  v=np.load(VOCAB)['trajectories'];self.vocabulary_count=len(v) if use_vocabulary else 0
  self.generator=PaperRAD(init.map_api,init.route_roadblock_ids,v if use_vocabulary else np.empty((0,81,3)))
 def expand(self,planner,pool,ego,obs,lights):
  rad=self.generator.generate(ego,obs,lights)
  # All RAD proposals reach geometry evaluation. No top-k, speed matching or
  # outcome-based preselection of vocabulary entries.
  geo=planner.cheap(rad['tracked'],ego);mask=(geo._multi_metrics[1:]>0).all(0)
  keys={np.round(x,7).tobytes() for x in pool['tracked']};keep=[];duplicate=0
  for i,x in enumerate(rad['tracked']):
   key=np.round(x,7).tobytes()
   if key in keys:duplicate+=1;continue
   keys.add(key)
   if mask[i]:keep.append(i)
  raw=rad['raw'];tracked=rad['tracked'];assert np.isfinite(raw).all() and np.isfinite(tracked).all()
  np.testing.assert_allclose(tracked[:,0,:3],np.broadcast_to([ego.rear_axle.x,ego.rear_axle.y,ego.rear_axle.heading],tracked[:,0,:3].shape),atol=1e-8,rtol=0)
  before=len(pool['tracked']);metadata=[dict(rad['metadata'][i],candidate_id='rad_'+rad['metadata'][i]['candidate_id']) for i in keep]
  if keep:pool=append(pool,dict(raw=raw[keep],tracked=tracked[keep],metadata=metadata))
  audit=dict(topology_rebuilt=True,paths=rad['topology_paths'],proposed_idm=rad['idm_count'],proposed_vocabulary=rad['vocabulary_count'],geometry_rejected=int((~mask).sum()),exact_duplicates=duplicate,accepted=len(keep),accepted_idm=sum(m['source']=='official_pdm_idm' for m in metadata),accepted_vocabulary=sum(m['source']=='training_vocabulary' for m in metadata),T_candidates=before)
  if planner.iteration==0:
   d=planner.audit_dir
   np.savez_compressed(d/'rad_unfiltered.npz',raw=raw,tracked=tracked,geometry_pass=mask)
   import json
   (d/'rad_unfiltered_metadata.json').write_text(json.dumps(rad['metadata'],indent=2))
   from preview_render import render
   render(rad,obs,d/'rad_all_candidates.png','RAD proposal expansion (before geometry filtering)')
   display=dict(rad,raw=pool['raw'],tracked=pool['tracked'],metadata=pool['metadata'])
   render(display,obs,d/'combined_candidates.png','T-R pool + geometry-accepted RAD proposals')
  return pool,audit
