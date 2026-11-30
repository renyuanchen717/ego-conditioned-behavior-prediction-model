import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PlotPolygon
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from rad_topology import local_xy
COLORS={'route':'#2563eb','adjacent_left':'#059669','adjacent_right':'#d97706',
        'opposing_left':'#c026d3','opposing_right':'#c026d3','training_vocabulary':'#dc2626'}

def draw_map(ax,api,ego,radius):
    layers=[SemanticMapLayer.LANE,SemanticMapLayer.LANE_CONNECTOR]
    near=api.get_proximal_map_objects(ego.rear_axle.point,radius,layers)
    for layer in layers:
        for obj in near[layer]:
            poly=local_xy(np.array(obj.polygon.exterior.coords),ego)
            ax.fill(poly[:,0],poly[:,1],color='#f0f1f3',zorder=0)
            ax.plot(poly[:,0],poly[:,1],color='#b7bec7',lw=.5,zorder=1)
            line=local_xy(np.array(obj.baseline_path.linestring.coords)[:,:2],ego)
            ax.plot(line[:,0],line[:,1],color='#ced3da',lw=.45,ls='--',zorder=1)

def render(result,obs,output,title):
    ego=result['ego'];api=result['map_api'];raw=result['raw'];tracked=result['tracked'];meta=result['metadata']
    # Full extent includes every candidate; keep a separate zoom for readability.
    allxy=local_xy(np.concatenate([raw[:,:,:2].reshape(-1,2),tracked[:,:,:2].reshape(-1,2)]),ego)
    radius=float(max(70,np.linalg.norm(allxy,axis=1).max()+8))
    fig,axs=plt.subplots(1,3,figsize=(21,8))
    fig.subplots_adjust(left=.055,right=.985,bottom=.11,top=.82,wspace=.20)
    labels=['Raw IDM references + vocabulary (all candidates)',
            'Official PDM tracking (all candidates)', 'Tracked candidates: local detail']
    for ax,arr,label in zip(axs,[raw,tracked,tracked],labels):
        draw_map(ax,api,ego,min(radius,200))
        for obj in obs.tracked_objects.tracked_objects:
            corners=local_xy(np.array(obj.box.geometry.exterior.coords),ego)
            ax.add_patch(PlotPolygon(corners,color='#718096',alpha=.55,zorder=3))
        seen=set()
        for xy,m in zip(arr[:,:,:2],meta):
            tag=m.get('topology',m['source']);color=COLORS.get(tag,'#2563eb');z=local_xy(xy,ego)
            ax.plot(z[:,0],z[:,1],color=color,lw=.8,alpha=.48,
                    label=tag.replace('_',' ') if tag not in seen else None,zorder=4)
            seen.add(tag)
        box=local_xy(np.array(ego.car_footprint.geometry.exterior.coords),ego)
        ax.add_patch(PlotPolygon(box,facecolor='#111827',edgecolor='white',zorder=6))
        ax.scatter([0],[0],s=15,color='white',zorder=7)
        ax.set_aspect('equal');ax.set_xlabel('Forward x [m]');ax.set_ylabel('Left y [m]')
        ax.set_title(label,fontsize=11);ax.grid(alpha=.15)
    low=allxy.min(0)-8;high=allxy.max(0)+8
    for ax in axs[:2]:ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1])
    axs[2].set_xlim(-15,65);axs[2].set_ylim(-30,30)
    axs[0].legend(loc='upper left',fontsize=8)
    fig.suptitle(title+f"\n{len(raw)} candidates | 8s, 10 Hz | unfiltered pool, not safety-certified",fontsize=13,y=.97)
    fig.savefig(output,dpi=150,bbox_inches='tight');plt.close(fig)
