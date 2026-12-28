"""Modify only isolated prefix code copies."""
from pathlib import Path
import sys
stage=Path(sys.argv[1])
assert sys.argv[2] in ['control','apply']
def before(file,anchor,src):
    path=stage/file
    text=path.read_text()
    assert text.count(anchor)==1
    path.write_text(text.replace(anchor,src+anchor))
before('optimized_forecast.py','        self.basis=basis()',"""        from box_apply import PairedBox
        self.pair=PairedBox(self.net)
""")
before('optimized_forecast.py','        result=top.cpu().numpy()',"""        self.box_inputs=(v,current,top)
""")
before('research_planner.py','        selected=self.choose(scores)',f"""        pair_record=None
        if predictions is not None:
            scores,pair_record=self.forecast.pair.compare(self,plan,ids,objects,vp,scores,{sys.argv[2]=='apply'})
""")
before('research_planner.py',"        if hasattr(self,'report'):self.report","""        record['box_pair']=pair_record
        record['ego_sample']=[float(ego.time_point.time_s),float(ego.rear_axle.x),float(ego.rear_axle.y),float(ego.dynamic_car_state.speed)]
""")
