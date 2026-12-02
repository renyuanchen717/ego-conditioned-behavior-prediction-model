"""VecQMDP package; lazy planner import permits alternate prediction backends."""
def __getattr__(name):
    if name == 'VecQMDPPlanner':
        from .vec_qmdp_planner_module import VecQMDPPlanner
        return VecQMDPPlanner
    raise AttributeError(name)
