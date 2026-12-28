"""Two deliberately selected failure diagnostics, not representative samples."""
from feasible_road import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

def show(ax,chart,sid,agent):
    i=np.flatnonzero((scene==int(sid,16))&(uid==agent)).item()
    r=next(json.loads(l) for l in (root/'test.jsonl').open() if json.loads(l)['scene']==sid)
    path=root/'records/test'/(Path(r['shard']).name+'.index')
    line=next(l for l in path.read_text().splitlines() if l.startswith(sid+' '))
    _,start,n,anchor=line.split()
    with path.with_suffix('.tfrecord').open('rb') as f:
        f.seek(int(start))
        s=Scenario.FromString(f.read(int(n)))
    assert s.scenario_id==sid
    c,sn=np.cos(yaw[i]),np.sin(yaw[i])
    for k,col,lw in [('lane','#cad2dc',.8),('road_edge','#303f50',2)]:
        lines=[]
        for m in s.map_features:
            if not m.HasField(k):continue
            poly=getattr(m,k).polyline
            if len(poly)<2:continue
            points=np.array([(p.x,p.y) for p in poly])
            lines.append((points-origin[i])@np.array([[c,-sn],[sn,c]]))
        ax.add_collection(LineCollection(lines,colors=col,linewidths=lw))
    arr=np.pad(np.stack([gt[i],native[i,0],six[i,0]]),((0,0),(1,0),(0,0)))
    for a,name,col,ls in zip(arr,['Recorded','NDPNet','A5-Six'],['#00805e','#2765c7','#d24b24'],['-','--','-']):
        ax.plot(*a.T,color=col,label=name,ls=ls,lw=2.2)
        ax.scatter(*a[-1],c=col,s=25)
        acc=np.linalg.norm(a[10:]-2*a[5:-5]+a[:-10],axis=-1)*4
        chart.plot(np.arange(5,76)/10,acc,color=col,lw=2,ls=ls)
    ax.scatter(0,0,c='black',marker='*',s=70,zorder=5)
    lim=arr.reshape(-1,2)
    ax.set_xlim(lim[:,0].min()-4,lim[:,0].max()+4)
    ax.set_ylim(lim[:,1].min()-5,lim[:,1].max()+5)
    ax.set_aspect('equal',adjustable='datalim')
    ax.set_title(f'{sid}   /   agent {agent}',fontsize=11,loc='left')
    ax.set(xlabel='Longitudinal position (m)',ylabel='Lateral position (m)')
    chart.axhline(8,color='#616976',lw=1,ls=':')
    chart.set(xlim=(0,8),ylim=(0,15),xlabel='Forecast time (s)',ylabel='Acceleration norm (m/s²)')
    chart.grid(alpha=.18)
    for a in [ax,chart]:a.spines[['top','right']].set_visible(False)

if __name__=='__main__':
    fig,axes=plt.subplots(2,2,figsize=(12,8),gridspec_kw={'height_ratios':[1.7,1]})
    for j,(s,a) in enumerate([('b60b3d1030ffa018',212),('1dc908f6b136ee0b',2300)]):
        show(*axes[:,j],s,a)
    fig.suptitle('Selected Top-1 failure cases   /   8 s vehicle forecasts',fontsize=16,y=.98)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,.943),frameon=False)
    fig.text(.5,.016,'Dark lines show map edges and medians. Light lines show lane centers. Acceleration uses adjacent 0.5 s windows.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.04,1,.91])
    fig.savefig(out/'cases.png',dpi=130)
