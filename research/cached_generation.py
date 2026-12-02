"""Exact per-step memoization for repeated PDM leading-object geometry queries.

The simulator invokes planners sequentially. Geometry.project is restored before
returning to the simulator, including on errors. No cache survives a planning step.
"""
from contextlib import contextmanager
from functools import wraps
from shapely.geometry.base import BaseGeometry

@contextmanager
def memoized_geometry(generator):
    original_project=BaseGeometry.project
    original_query=generator._get_intersecting_objects
    had_instance_query='_get_intersecting_objects' in generator.__dict__
    previous_instance_query=generator.__dict__.get('_get_intersecting_objects')
    projections={};geometries={};intersections={}
    stats=dict(projection_queries=0,projection_hits=0,intersection_queries=0,intersection_hits=0)
    def project(geometry,other,normalized=False):
        if not isinstance(other,BaseGeometry):return original_project(geometry,other,normalized=normalized)
        stats['projection_queries']+=1
        key=(id(geometry),other,normalized)
        try:
            if key in projections:
                stats['projection_hits']+=1;return projections[key]
        except TypeError:return original_project(geometry,other,normalized=normalized)
        geometries[id(geometry)]=geometry  # Prevent identity reuse within this scope.
        result=original_project(geometry,other,normalized=normalized)
        projections[key]=result;return result
    def query(indices,time_index):
        stats['intersection_queries']+=1
        key=(generator._proposal_manager[indices[0]].lateral_idx,time_index)
        if key in intersections:
            stats['intersection_hits']+=1;return intersections[key]
        result=original_query(indices,time_index);intersections[key]=result;return result
    BaseGeometry.project=project;generator._get_intersecting_objects=query
    try:yield stats
    finally:
        BaseGeometry.project=original_project
        if had_instance_query:generator._get_intersecting_objects=previous_instance_query
        else:del generator._get_intersecting_objects

def cache_generation(method):
    @wraps(method)
    def wrapped(planner,*args,**kwargs):
        if not planner.config.get('cache_leader_geometry'):return method(planner,*args,**kwargs)
        with memoized_geometry(planner.base._generator) as stats:
            result=method(planner,*args,**kwargs)
        planner.generation_cache_stats=stats
        return result
    return wrapped
