"""Capture planner inputs in the private A4 stage. No score changes."""
from pathlib import Path
import sys
stage=Path(sys.argv[1])
def before(file,anchor,src):
    path=stage/file
    text=path.read_text()
    assert text.count(anchor)==1
    path.write_text(text.replace(anchor,src+anchor))
before('optimized_forecast.py','        result=top.cpu().numpy()',"""        self.replay_x={k:t.detach().cpu() for k,t in v.items()}
        self.replay_current=current.cpu()
""")
before('research_planner.py','        selected=self.choose(scores)',"""        if predictions is not None:
            assert np.array_equal(plan[self.take][self.inverse],plan)
            box_record=dict(x=self.forecast.replay_x,current=self.forecast.replay_current,
                plans=torch.tensor(plan[self.take],dtype=torch.float32),
                ids=list(map(str,ids)),sizes=torch.tensor([[objects[i].box.length,objects[i].box.width] for i in ids]),
                ego_size=(float(vp.length),float(vp.width)),inverse=torch.tensor(self.inverse,dtype=torch.long),
                baseline=int(self.choose(scores.copy())),scores=torch.tensor(scores.copy()),
                top=torch.tensor(local),step=int(self.iteration))
            torch.save(box_record,self.output/('box_%03d.pt'%self.iteration))
""")
