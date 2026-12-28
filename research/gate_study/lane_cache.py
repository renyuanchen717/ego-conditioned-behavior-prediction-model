"""Extract directed local lane paths from WOMD maps and anchor states only."""
import os,json,sys,time
from collections import deque,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from waymo_open_dataset.protos.scenario_pb2 import Scenario

root=Path(os.environ['RAD_OUTPUT'])
out=root/'gate_study/lanes_v1'
def bounds(lanes):
    keys=[k for k,(xy,_) in lanes.items() if len(xy)>1]
    if not keys:return keys,np.empty((0,2)),np.empty((0,2))
    return keys,np.stack([lanes[k][0].min(0) for k in keys]),np.stack([lanes[k][0].max(0) for k in keys])

def paths(state,lanes,index=None):
    speed=np.hypot(state.velocity_x,state.velocity_y)
    c,s=np.cos(state.heading),np.sin(state.heading)
    origin=np.array([state.center_x,state.center_y])
    rotation=np.array([[c,-s],[s,c]])
    starts=[]
    keys=lanes
    if index is not None:
        ids,lo,hi=index
        keys=[ids[i] for i in np.flatnonzero(((lo-origin<=4)&(origin-hi<=4)).all(1))]
    for key in keys:
        xy=lanes[key][0]
        if len(xy)<2:continue
        d=((xy-origin)**2).sum(1)
        j=d.argmin()
        if d[j]>16:continue
        direction=xy[min(j+3,len(xy)-1)]-xy[max(j-3,0)]
        cos=(direction@rotation)[0]/max(np.linalg.norm(direction),1e-5)
        if cos>.5:starts.append((np.sqrt(d[j])+3*(1-cos),key,j))
    bank=np.zeros((6,81,2),np.float32)
    lengths=np.zeros(6,np.float32)
    count=0
    for cost,key,j in sorted(starts)[:3]:
        queue=deque([(lanes[key][0][j:],(key,))])
        checked=0
        while queue and checked<48 and count<6:
            xy,seq=queue.popleft()
            checked+=1
            arc=np.r_[0.,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
            children=[]
            if arc[-1]<160 and len(seq)<12:
                for child in lanes[seq[-1]][1]:
                    if child in lanes and child not in seq:
                        nxt=lanes[child][0]
                        if len(nxt)>1 and np.linalg.norm(nxt[0]-xy[-1])<4:
                            children.append((np.vstack((xy,nxt)),seq+(child,)))
            if children:
                queue.extend(children)
                continue
            if arc[-1]<8:continue
            local=(xy-origin)@rotation
            grid=np.arange(81)*2
            sample=np.stack([np.interp(grid,arc,y) for y in local.T],1)
            # Start at target centre and decay the initial centreline offset.
            sample-=sample[:1]*np.exp(-grid[:,None]/8)
            if count and np.any(np.linalg.norm(bank[:count]-sample,axis=-1).max(1)<2):continue
            bank[count]=sample
            lengths[count]=min(160,arc[-1])
            count+=1
    return bank,lengths,speed

def shard(job):
    index,requests=job
    rows=[]
    with index.with_suffix('.tfrecord').open('rb') as f:
        for line in index.read_text().splitlines():
            sid,offset,length,anchor=line.split()
            if sid not in requests:continue
            f.seek(int(offset))
            scene=Scenario.FromString(f.read(int(length)))
            assert scene.scenario_id==sid
            agents=[(t.id,t.states[int(anchor)]) for t in scene.tracks if t.id in requests[sid] and t.states[int(anchor)].valid]
            if not agents:continue
            lanes={m.id:(np.array([(p.x,p.y) for p in m.lane.polyline]),list(m.lane.exit_lanes))
                   for m in scene.map_features if m.HasField('lane') and m.lane.type in (1,2)}
            boxes=bounds(lanes)
            for uid,state in agents:
                rows.append((int(sid,16)%(2**63-1),uid,*paths(state,lanes,boxes)))
    return rows

def main(split):
    assert split in ('train','val')
    start=time.time()
    out.mkdir(exist_ok=True)
    jobs=defaultdict(dict)
    for i,line in enumerate((root/(split+'.jsonl')).open()):
        if split=='train' and i>=48*1024:break
        r=json.loads(line)
        ids={u for u,t,*_ in r['reactors'] if t==1}
        if ids:jobs[root/'records'/split/(Path(r['shard']).name+'.index')][r['scene']]=ids
    data=[]
    with ProcessPoolExecutor(max_workers=24) as pool:
        for j,rows in enumerate(pool.map(shard,jobs.items())):
            data.extend(rows)
            if j%300==0:print(split,j,len(data),round(time.time()-start,2),flush=True)
    arr={k:np.asarray(a) for k,a in zip(('scene','uid','lanes','length','speed'),zip(*data))}
    assert len(set(zip(arr['scene'],arr['uid'])))==len(data)
    print(split,len(data),np.bincount((arr['length']>0).sum(1)),time.time()-start,flush=True)
    np.savez(out/(split+'.npz'),**arr)
if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
