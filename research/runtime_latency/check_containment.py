import numpy as np,shapely
from shapely.geometry import Polygon,MultiPolygon
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
a=Polygon([(0,0),(6,0),(6,6),(0,6)],holes=[[(1,1),(2,1),(2,2),(1,2)]])
polys=[a,MultiPolygon([shapely.box(10,0,11,1),shapely.box(-11,0,-10,1)]),a,Polygon()]
m=PDMOccupancyMap(list(map(str,range(len(polys)))),polys)
q=np.array([[0,0],[1,1],[1.5,1.5],[2,2],[3,3],[0,3],[1e-14,3],[-1e-14,3],[0,np.inf],[np.nan,0],[10.5,.2]])
for pts in (q,q[0:0],q[0:1],q[4:5],np.repeat(q[4:5],5,axis=0),q[8:10]):
    ref=np.array([shapely.vectorized.contains(p,pts[:,0],pts[:,1]) for p in polys])
    np.testing.assert_array_equal(ref,m.points_in_polygons(pts))
print('Boundary, hole, multipolygon, duplicate, degenerate and nonfinite checks passed')
