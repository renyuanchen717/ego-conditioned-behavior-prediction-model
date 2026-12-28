"""Planar map crossing diagnostics for test vehicles. Does not infer traffic-law compliance."""
import numpy as np,shapely
from lane_cache import Scenario,root,defaultdict,ProcessPoolExecutor,json,os,Path
# Audit A6 only when explicitly requested. The comparison slots are A5 and A6.
panel=os.getenv('A6_AUDIT_SPLIT')
if panel is not None and panel not in ('val','test'):raise ValueError(panel)
split=panel or 'test'
out=root/'gate_study/a6_v1'/split if panel else root/'gate_study/six_v1/feasible'
if panel and os.getenv("A61_VAL")=="1":
    assert split=="val"
    out=root/"gate_study/a61_v1/val"
def load(k):return np.load(out/(k+'.npy'),mmap_mode='r')
scene,uid,typ,origin,yaw,valid,gt,native,six=map(load,'scene uid typ origin yaw valid gt native six'.split())

def footprint(paths,length,width,yaw,tree):
    # Exact rectangle vs polyline at samples; vehicle headings follow displacement.
    hit=np.zeros((13,81),bool)
    ix,_=tree.query(shapely.linestrings(paths),predicate='dwithin',distance=np.hypot(length,width)/2+.01)
    ix=np.unique(ix)
    if len(ix):
        points=paths[ix]
        delta=np.diff(points,axis=1,prepend=points[:,:1])
        moving=np.linalg.norm(delta,axis=-1)>.05
        h=np.arctan2(delta[...,1],delta[...,0])
        h[:,0]=yaw
        pick=np.maximum.accumulate(moving*np.arange(81),axis=1)
        h=np.take_along_axis(h,pick,axis=1)
        u=np.stack([np.cos(h),np.sin(h)],-1)*length/2
        v=np.stack([-np.sin(h),np.cos(h)],-1)*width/2
        corners=np.stack([points+u+v,points+u-v,points-u-v,points-u+v],axis=-2)
        box=shapely.polygons(corners.reshape(-1,4,2))
        k,_=tree.query(box,predicate='intersects')
        hit[ix[k//81],k%81]=True
    return hit

def one(s,indices,anchor):
    ids={uid[i] for i in indices}
    actors={t.id:t.states[anchor] for t in s.tracks if t.id in ids}
    lines=[]
    kinds=[]
    for m in s.map_features:
        if m.HasField('road_edge') and m.road_edge.type in (1,2):
            poly=m.road_edge.polyline
            kind=m.road_edge.type
        elif m.HasField('road_line') and m.road_line.type in (2,3,6,7):
            poly=m.road_line.polyline
            kind=3
        else:continue
        if len(poly)>1:
            lines.append(shapely.LineString([(p.x,p.y) for p in poly]))
            kinds.append(kind)
    kinds=np.array(kinds)
    tree=shapely.STRtree(lines)
    edges=shapely.STRtree([g for g,k in zip(lines,kinds) if k<=2])
    rows=[]
    for i in indices:
        a=actors[uid[i]]
        assert a.valid and np.linalg.norm(origin[i]-[a.center_x,a.center_y])<.02
        assert abs(np.cos(yaw[i]-a.heading)-1)<1e-4
        c,sn=np.cos(float(yaw[i])),np.sin(float(yaw[i]))
        rot=np.array([[c,sn],[-sn,c]])
        paths=np.concatenate([gt[i,None],native[i],six[i]])
        paths=np.pad(paths,((0,0),(1,0),(0,0)))@rot+origin[i]
        if not valid[i].all():paths[0]=origin[i]
        tracks=shapely.linestrings(paths)
        flags=np.zeros((13,3),dtype=bool)
        ix,j=tree.query(tracks,predicate='crosses')
        if len(ix):flags[ix,kinds[j]-1]=True
        velocity=np.array([a.velocity_x,a.velocity_y])@rot.T
        footprint_hits=footprint(paths,a.length,a.width,a.heading,edges)
        rows.append((i,flags,[np.any(kinds<=2),np.any(kinds==3)],velocity,[a.length,a.width],footprint_hits))
    return rows

def shard(job):
    path,req=job
    result=[]
    with path.with_suffix('.tfrecord').open('rb') as f:
        for line in path.read_text().splitlines():
            sid,offset,size,anchor=line.split()
            if sid not in req:continue
            f.seek(int(offset))
            s=Scenario.FromString(f.read(int(size)))
            assert s.scenario_id==sid
            result.extend(one(s,req[sid],int(anchor)))
    return result

def main():
    vehicles=np.flatnonzero(typ==1)
    lookup=defaultdict(list)
    for i in vehicles:lookup[int(scene[i])].append(i)
    jobs=defaultdict(dict)
    for line in (root/(split+'.jsonl')).open():
        r=json.loads(line)
        if int(r['scene'],16) not in lookup:continue
        path=root/'records'/split/(Path(r['shard']).name+'.index')
        jobs[path][r['scene']]=lookup[int(r['scene'],16)]
    rows=[]
    with ProcessPoolExecutor(max_workers=16) as pool:
        for j,b in enumerate(pool.map(shard,jobs.items())):
            rows.extend(b)
            if j%100==0:print(j,len(rows),flush=True)
    ids,flags,has,vel,dim,hits=map(np.asarray,zip(*rows))
    order=np.argsort(ids)
    np.testing.assert_array_equal(ids[order],vehicles)
    np.savez(out/'road.npz',ids=vehicles,flags=flags[order],has=has[order],vel=vel[order],dim=dim[order],hits=hits[order])
    print(len(rows),has.sum(0))
if __name__=='__main__':main()
