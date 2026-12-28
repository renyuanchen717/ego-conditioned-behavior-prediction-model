"""Add a shadow hook only to a freshly staged research copy."""
from pathlib import Path
import sys
stage=Path(sys.argv[1])
def insert(name,marker,code):
    path=stage/name
    src=path.read_text()
    assert src.count(marker)==1
    path.write_text(src.replace(marker,code+marker))

insert('optimized_forecast.py','        self.basis=basis()',"""        from risk_shadow import Shadow
        self.shadow=Shadow(self.net)
""")
insert('optimized_forecast.py','        result=top.cpu().numpy()',"""        self.shadow.run(v,current,unique,top)
""")
insert('research_planner.py','        selected=self.choose(scores)',"""        if predictions is not None:
            self.forecast.shadow.record(self,scores)
""")
