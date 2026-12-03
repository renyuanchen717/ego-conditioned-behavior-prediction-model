"""Read nearby driving surfaces directly from the currently available HD map."""
import numpy as np
import shapely
from nuplan.common.maps.maps_datatypes import SemanticMapLayer


def mapped_surface(base, ego):
    position = ego.center.point.array
    if hasattr(base, 'surface_origin') and np.linalg.norm(position-base.surface_origin) < 35:
        return base.surface
    frame = base._map_api._get_vector_map_layer(SemanticMapLayer.DRIVABLE_AREA)
    x, y = position
    radius = 180.
    local = frame.cx[x-radius:x+radius, y-radius:y+radius]
    polygons = local.geometry.to_numpy()
    assert len(polygons), 'Current neighbourhood has no mapped driving surface'
    if not shapely.is_valid(polygons).all():
        polygons = shapely.make_valid(polygons)
    base.surface = shapely.union_all(polygons)
    shapely.prepare(base.surface)
    base.surface_origin = position.copy()
    return base.surface
