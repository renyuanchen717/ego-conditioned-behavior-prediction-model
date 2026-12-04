"""Optional minimum intersection area for TTC look-ahead, not direct collision scoring."""
import copy
import numpy as np
import shapely
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PROGRESS_DISTANCE_THRESHOLD,WEIGHTED_METRICS_WEIGHTS,WeightedMetricIndex

class MinimumAreaMap:
    def __init__(self,occupancy,minimum_area):
        self.occupancy=occupancy;self.minimum_area=minimum_area
    def __getattr__(self,name):return getattr(self.occupancy,name)
    def __getitem__(self,key):return self.occupancy[key]
    def query(self,geometry,predicate=None):
        pairs=self.occupancy.query(geometry,predicate=predicate)
        if predicate!='intersects' or len(pairs)==0 or pairs.shape[1]==0:return pairs
        areas=shapely.area(shapely.intersection(np.asarray(geometry)[pairs[0]],self.occupancy._geometries[pairs[1]]))
        return pairs[:,areas>=self.minimum_area]

class ResearchScorer(PDMScorer):
    def __init__(self,sampling,minimum_ttc_overlap_area=0.,ttc_weight=None,
                 smooth_low_progress=False):
        super().__init__(sampling);self.minimum_ttc_overlap_area=float(minimum_ttc_overlap_area)
        self.ttc_weight=ttc_weight
        self.smooth_low_progress=smooth_low_progress
        assert self.minimum_ttc_overlap_area>=0
        assert ttc_weight is None or ttc_weight>=0
    def _calculate_ego_area(self):
        from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex
        coords=self._ego_coords
        indices,contained=self._drivable_area_map.local_containment(coords.reshape(-1,2))
        inside=contained.reshape((len(indices),*coords.shape[:-1]))
        corners=inside[...,:4]
        self._ego_areas[:,:,EgoAreaIndex.MULTIPLE_LANES]=(
            (corners.any(axis=-1).sum(axis=0)>1) & ~corners.all(axis=-1).any(axis=0))
        route=np.array([self._drivable_area_map.tokens[i] in self._route_lane_dict for i in indices],dtype=bool)
        self._ego_areas[:,:,EgoAreaIndex.ONCOMING_TRAFFIC]=~inside[route,...,-1].any(axis=0)
        self._ego_areas[:, :, EgoAreaIndex.NON_DRIVABLE_AREA] = ~shapely.covers(
            self._drivable_area_map.surface, self._ego_polygons
        )

    def _aggregate_scores(self):
        original=super()._aggregate_scores()
        if self.ttc_weight is None and not self.smooth_low_progress:return original
        weights=WEIGHTED_METRICS_WEIGHTS.copy()
        if self.ttc_weight is not None:
            weights[WeightedMetricIndex.TTC]=self.ttc_weight
        valid=self._multi_metrics.prod(axis=0)
        if self.smooth_low_progress:
            progress=self._progress_raw*valid
            self._weighted_metrics[WeightedMetricIndex.PROGRESS]=progress/max(PROGRESS_DISTANCE_THRESHOLD,float(progress.max()))
        return valid*(self._weighted_metrics*weights[:,None]).sum(axis=0)/weights.sum()
    def _calculate_ttc(self):
        if not self.minimum_ttc_overlap_area:return super()._calculate_ttc()
        original=self._observation
        temporary=copy.copy(original)
        temporary._occupancy_maps=[MinimumAreaMap(o,self.minimum_ttc_overlap_area) for o in original._occupancy_maps]
        self._observation=temporary
        try:return super()._calculate_ttc()
        finally:self._observation=original
