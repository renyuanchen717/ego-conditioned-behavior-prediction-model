"""Train-only nearest road-edge samples for the frozen A5 trajectories."""
from lane_cache import root,Scenario,Path,json,np,defaultdict,ProcessPoolExecutor
from scipy.spatial import cKDTree
out=root/'gate_study/a6_v1'
def pack():
    import torch
    from lane_model import dataset
    from six_eval import models,basis,decode
    out.mkdir(exist_ok=True)
    d=dataset('train')
    with torch.inference_mode():
        y=decode(*models(True),d['features'],d['agent'],d['native'],basis(),True)[0]
        np.save(out/'reference.npy',torch.cat([y,d['gt'][:,None]],1)[:,:,4::5].cpu().numpy())
        np.savez(out/'ids.npz',scene=d['scene'].cpu().numpy(),uid=d['uid'].cpu().numpy())
def init():
    global ref,uid
    ref=np.load(out/'reference.npy',mmap_mode='r')
    uid=np.load(out/'ids.npz')['uid']
def shard(job):
    index,req=job
    result=[]
    with index.with_suffix('.tfrecord').open('rb') as f:
        for line in index.read_text().splitlines():
            sid,ofs,size,k=line.split()
            if sid not in req:continue
            f.seek(int(ofs))
            scene=Scenario.FromString(f.read(int(size)))
            assert scene.scenario_id==sid
            states={t.id:t.states[int(k)] for t in scene.tracks}
            lines=[np.array([(p.x,p.y) for p in m.road_edge.polyline]) for m in scene.map_features
                   if m.HasField('road_edge') and m.road_edge.type in (1,2) and len(m.road_edge.polyline)>1]
            if lines:
                edge=np.concatenate(lines)
                tree=cKDTree(edge)
            for i in req[sid]:
                a=states[uid[i]]
                dims=[a.length,a.width]
                c,s=np.cos(a.heading),np.sin(a.heading)
                rot=np.array([[c,-s],[s,c]])
                xy=np.array([a.center_x,a.center_y])
                y=ref[i]
                v=np.diff(y,axis=1,prepend=np.zeros_like(y[:,:1]))
                h=np.arctan2(v[...,1],v[...,0])
                h[np.linalg.norm(v,axis=-1)<.25]=0
                q=y[:,:,None]+np.stack([np.cos(h),np.sin(h)],-1)[:,:,None]*np.array([-1,0,1])[None,None,:,None]*max(0,(a.length-a.width)/2)
                if lines:
                    dist,ix=tree.query(q@rot.T+xy)
                    pts=(edge[ix]-xy)@rot
                    pts[dist>6]=1000.
                else:pts=np.full_like(q,1000.)
                result.append((i,dims,pts.astype('f')))
    return result

def main():
    data=np.load(out/'ids.npz')
    lookup=defaultdict(list)
    for i,key in enumerate(data['scene']):lookup[key].append(i)
    jobs=defaultdict(dict)
    for j,line in enumerate((root/'train.jsonl').open()):
        if j>=48*1024:break
        r=json.loads(line)
        ids=lookup[int(r['scene'],16)%(2**63-1)]
        if ids:jobs[root/'records/train'/(Path(r['shard']).name+'.index')][r['scene']]=ids
    rows=[]
    with ProcessPoolExecutor(max_workers=16,initializer=init) as pool:
        for j,b in enumerate(pool.map(shard,jobs.items())):
            rows.extend(b)
            if j%200==0:print(j,len(rows),flush=True)
    ids,dims,pts=map(np.asarray,zip(*rows))
    order=np.argsort(ids)
    np.testing.assert_array_equal(ids[order],np.arange(len(data['uid'])))
    np.savez(out/'cache.npz',dims=dims[order].astype('f'),points=pts[order])
    print('complete',len(rows))
if __name__=='__main__':
    import sys
    if 'pack' in sys.argv:pack()
    else:main()
