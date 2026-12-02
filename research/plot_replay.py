import os,sys,json,collections,collections.abc,io
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
replay=Path(sys.argv[1]);report=json.loads((replay/'replay_agreement.json').read_text());root=Path(report['source']);step=report['step'];data=np.load(replay/f'replay_step_{step}.npz',allow_pickle=True)
log=SimulationLog.load_data(next(root.glob('simulation_log/**/*.msgpack.xz')));sample=log.simulation_history.data[step];ego=sample.ego_state;origin=ego.rear_axle.point.array;c,s=np.cos(ego.rear_axle.heading),np.sin(ego.rear_axle.heading);rotation=np.array([[c,-s],[s,c]])
def xy(a):return (np.asarray(a)-origin)@rotation
fig,ax=plt.subplots(figsize=(10,6))
for layer in log.scenario.map_api.get_proximal_map_objects(ego.rear_axle.point,50,[L.LANE,L.LANE_CONNECTOR]).values():
 for lane in layer:
  a=xy(np.array(lane.polygon.exterior.coords)[:,:2]);ax.plot(a[:,0],a[:,1],color='.7',lw=.8)
for obj in sample.observation.tracked_objects.tracked_objects:
 a=xy(np.array(obj.box.geometry.exterior.coords)[:,:2]);ax.fill(a[:,0],a[:,1],color='.5',alpha=.6)
a=xy(np.array(ego.car_footprint.geometry.exterior.coords)[:,:2]);ax.fill(a[:,0],a[:,1],color='darkgreen',alpha=.4)
for i,candidate in enumerate(data['tracked8']):
 a=xy(candidate[:41,:2]);ax.plot(a[:,0],a[:,1],color='steelblue' if data['scores'][i]>0 else 'tomato',lw=1,alpha=.7);ax.text(a[-1,0],a[-1,1],str(i),fontsize=6)
ax.set(xlim=(-5,20),ylim=(-12,15),xlabel='Current ego forward (m)',ylabel='Current ego left (m)',title=f'Development decision at step{step}: blue positive-score, red rejected, green ego')
ax.set_aspect('equal');fig.tight_layout();fig.savefig(replay/'geometry.png',dpi=160)
