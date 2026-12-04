"""Shadow checks on identical live inputs. Enabled only for the isolated audit."""
import importlib.util
import json
import os
from pathlib import Path
import numpy as np
import torch


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def install():
    import portfolio
    from research_planner import ResearchPlanner
    from robust_ttc import ResearchScorer
    from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.pdm_generator import PDMGenerator
    root=Path(os.environ['VE_WORK'])/'runtime-three-planning'
    previous=module('reference_context',root/'runtime/direct_dm2i_live_context.py')
    converter=module('reference_graph',root/'runtime/ndp_adapter/nuplan_converter.py')
    previous.map_graph=converter.map_graph
    previous.APIS=converter.APIS
    reference_generator=module('tuplan_garage.planning.simulation.planner.pdm_planner.proposal.sub200_reference',next((root/'third_party/tuplan_garage').rglob('pdm_generator.py')))
    old_scene=portfolio.PriorProposal.scene_context
    base=module('reference_scorer',root/'research/robust_ttc.py')
    original_area=ResearchScorer._calculate_ego_area
    original_leader=PDMGenerator._update_leading_agents
    original_scores=ResearchPlanner.conditional_scores
    tally={'scene':0,'leaders':0,'lane_masks':0,'scores':0,'scored_candidates':0}
    def scene(self,inp):
        old_scene(self,inp)
        ref,origin=previous.context(inp,self._map_api,self.signal_history)
        np.testing.assert_array_equal(origin,self.scene_origin)
        assert ref['metadata']==self.ctx['metadata']
        for expected,actual in zip(ref['data'].stores,self.ctx['data'].stores,strict=True):
            assert expected._key==actual._key and set(expected)==set(actual)
            for key,v in expected.items():
                if torch.is_tensor(v):assert torch.equal(v,actual[key]),(key,expected._key)
                else:assert v==actual[key]
        tally['scene']+=1
    def leader(self,indices,t,independent=False):
        original_leader(self,indices,t,independent=independent)
        actual=self._leading_agent_array[indices,t].copy()
        batches=([i] for i in indices) if independent else [indices]
        for batch in batches:reference_generator.PDMGenerator._update_leading_agents(self,batch,t)
        np.testing.assert_array_equal(actual,self._leading_agent_array[indices,t])
        tally['leaders']+=1
    def area(self):
        original_area(self)
        actual=self._ego_areas.copy();self._ego_areas.fill(False)
        # Original ResearchScorer calls super(); invoke its PDM base explicitly.
        from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
        from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex
        import shapely
        PDMScorer._calculate_ego_area(self)
        self._ego_areas[:,:,EgoAreaIndex.NON_DRIVABLE_AREA]=~shapely.covers(self._drivable_area_map.surface,self._ego_polygons)
        np.testing.assert_array_equal(actual,self._ego_areas)
        tally['lane_masks']+=1
    def scores(self,states,ego,forecast,ids,objects,cv_scorer=None):
        if cv_scorer is None:return original_scores(self,states,ego,forecast,ids,objects,cv_scorer)
        def snapshot(result):
            return [result.copy(),self.choose(result),*[getattr(self.scorer,k).copy() for k in
                    ('_multi_metrics','_weighted_metrics','_ttc_time_idcs','_collision_time_idcs','_progress_raw')]]
        first=snapshot(original_scores(self,states,ego,forecast,ids,objects,cv_scorer))
        self.scorer=cv_scorer
        os.environ['VE_EXHAUSTIVE_SCORING']='1'
        try: result=original_scores(self,states,ego,forecast,ids,objects,cv_scorer)
        finally: del os.environ['VE_EXHAUSTIVE_SCORING']
        for a,b in zip(first,snapshot(result)):np.testing.assert_array_equal(a,b)
        tally['scores']+=1;tally['scored_candidates']+=len(states)
        (Path(os.environ['VE_OUTPUT'])/'parity.json').write_text(json.dumps(tally))
        return result
    portfolio.PriorProposal.scene_context=scene
    PDMGenerator._update_leading_agents=leader
    ResearchScorer._calculate_ego_area=area
    ResearchPlanner.conditional_scores=scores
