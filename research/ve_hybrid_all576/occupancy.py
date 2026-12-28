"""Candidate-indexed occupancy with exact polygon intersection after a conservative box test."""
import time
import copy
import numpy as np
import shapely

class Layer:
    def __init__(self, layer, poses, ids, sizes, stats):
        self.layer=layer
        self.tokens=layer.tokens
        self.stats=stats
        pairs=[(i,layer.token_to_idx[t]) for i,t in enumerate(ids) if t in layer.token_to_idx]
        self.src,self.dst=np.array(pairs,dtype=int).reshape(-1,2).T
        self.replace=np.zeros(len(self.tokens),bool)
        self.replace[self.dst]=True
        self.poses=poses
        self.radius=np.hypot(*sizes[self.src].T)/2+1e-7
        self.sizes=sizes

    def geometry_for(self,i,token):
        return self.hits.get((i,token),self.layer[token])

    def query(self,polygons,predicate):
        start=time.perf_counter()
        assert predicate=='intersects' and len(polygons)==len(self.poses)
        self.hits={}
        # The original map still provides all non-forecasted actors, lights and static objects.
        original=self.layer.query(polygons,predicate=predicate)
        original=original[:,~self.replace[original[1]]]
        box=shapely.bounds(polygons)
        x,y=self.poses[:,self.src,:2].transpose(2,0,1)
        r=self.radius
        cand,agent=np.nonzero((x>=box[:,0,None]-r)&(x<=box[:,2,None]+r)&
                              (y>=box[:,1,None]-r)&(y<=box[:,3,None]+r))
        if len(cand):
            src=self.src[agent]
            v=self.poses[cand,src]
            offsets=np.array([[1,1],[-1,1],[-1,-1],[1,-1],[1,1]])[None]*self.sizes[src,None]/2
            c,s=np.cos(v[:,2]),np.sin(v[:,2])
            rotation=np.stack([c,s,-s,c],axis=-1).reshape(-1,2,2)
            boxes=shapely.polygons(offsets@rotation+v[:,None,:2])
            valid=shapely.intersects(polygons[cand],boxes)
            i,j=cand[valid],self.dst[agent[valid]]
            self.hits={(a,self.tokens[b]):g for a,b,g in zip(i,j,boxes[valid])}
            original=np.concatenate((original,np.stack((i,j))),axis=1)
        self.stats['occupancy']+=time.perf_counter()-start
        return original

def indexed(base,predictions,ids,objects,stats):
    start=time.perf_counter()
    result=copy.copy(base)
    sizes=np.array([[objects[t].box.length,objects[t].box.width] for t in ids])
    assert np.isfinite(predictions).all()
    result._occupancy_maps=[Layer(layer,predictions[:,:,k],ids,sizes,stats)
                            for k,layer in enumerate(base._occupancy_maps[:50])]
    assert len(result._occupancy_maps)==50
    stats['occupancy']+=time.perf_counter()-start
    return result
