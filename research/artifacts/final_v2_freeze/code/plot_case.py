"""Plot observed geometry and closed-loop traces from development SimulationLogs."""
import os,sys,json,collections,collections.abc,io
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
# Old logs embedded CUDA modules; analysis loads their tensors on CPU only.
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
roots=[Path(x) for x in sys.argv[1:]];fig,axes=plt.subplots(1,len(roots),figsize=(6*len(roots),4),squeeze=False)
for ax,root in zip(axes[0],roots):
 log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')))
 history=log.simulation_history.data;ego=history[0].ego_state;origin=ego.rear_axle.point.array
 # Rotate into initial ego forward/left axes for readable comparisons.
 angle=ego.rear_axle.heading;c,s=np.cos(angle),np.sin(angle);rotation=np.array([[c,-s],[s,c]])
 def transform(x):return (np.asarray(x)-origin)@rotation
 objects=log.scenario.map_api.get_proximal_map_objects(ego.rear_axle.point,100,[L.LANE,L.LANE_CONNECTOR])
 for layer in objects.values():
  for lane in layer:
   xy=transform(np.asarray(lane.polygon.exterior.coords)[:,:2]);ax.plot(xy[:,0],xy[:,1],color='.75',lw=.6)
 for obj in history[0].observation.tracked_objects.tracked_objects:
  xy=transform(np.asarray(obj.box.geometry.exterior.coords)[:,:2]);ax.fill(xy[:,0],xy[:,1],color='.6',alpha=.5)
 first=np.load(root/'first_step.npz',allow_pickle=True);step=json.loads((root/'steps.jsonl').read_text().splitlines()[0])
 for candidate in first['tracked8']:
  xy=transform(candidate[:,:2]);ax.plot(xy[:,0],xy[:,1],color='steelblue',alpha=.2,lw=.6)
 trace=transform([x.ego_state.rear_axle.point.array for x in history[:120]])
 ax.plot(trace[:,0],trace[:,1],color='darkgreen',lw=2,label='Executed first 12 s')
 selected=transform(first['tracked8'][step['selected'],:,:2]);ax.plot(selected[:,0],selected[:,1],'--',color='darkorange',lw=1.5,label='Initial winning 8 s rollout')
 ax.plot(0,0,'ko',ms=5);ax.set_xlim(-5,85);ax.set_ylim(-20,20);ax.set_aspect('equal');ax.set_xlabel('Initial ego forward (m)');ax.set_ylabel('Initial ego left (m)')
 summary=json.loads((root.parent/'summary.json').read_text());row=next(x for x in summary['per_scenario'] if x['token']==root.name)
 ax.set_title(f"{summary['config']['name']}\nFull 30 s scenario score: {row['score']:.2f}");ax.legend(fontsize=8)
fig.suptitle('Synthetic parked-vehicle development case; identical initial scene')
fig.tight_layout();file=Path(os.environ.get('PLOT_OUTPUT',bootstrap.REPO/'research/reports/obstacle_candidate_comparison.png'));fig.savefig(file,dpi=180);print(file)
