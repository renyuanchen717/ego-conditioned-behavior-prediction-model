"""Add the frozen per-plan G5 policy from parallel.py to a compact head."""
import sys
from pathlib import Path
p=Path(sys.argv[1])/'optimized_forecast.py'
s=p.read_text()
def add(before,code):
    global s
    assert s.count(before)==1,before
    s=s.replace(before,code+before)
add("        self.calls=0", """        from study import Gate
        ck=torch.load(Path(__file__).with_name('G5.pt'),weights_only=True,map_location='cpu')
        self.gate=Gate()
        self.gate.load_state_dict(ck['model'])
        self.gate.cuda().eval().requires_grad_(False)
        self.cut=ck['cuts']['0.7']
        self.w=torch.tensor([.30,.35,.35],device='cuda')
""")
add("        def decode(block", """        complete=x['history_mask'][idx].all(-1).cuda()
        gates=[]
""")
add("            return y.reshape", """            score=self.gate(feats,expanded('agent_features'),feats.new_zeros(b*a,3))@self.w
            use=(score>=self.cut)&complete[rows%a]
            native_pick=v['native_prob'][rows%a].argmax(1)
            pick=torch.where(use,pick,native_pick)
            y=torch.where(use[:,None,None],y,v['native'][rows%a,native_pick])
            gates.append(use.reshape(b,a))
""")
add("                parts=[decode","                gates.clear()\n")
add("        self.actual_batch=width","""        active=torch.cat(gates)
        assert active.shape==pick.shape
        with (self.path/'g5.jsonl').open('a') as file:
            print(json.dumps([int(active.sum()),active.numel(),int((active.any(0)&~active.all(0)).sum()),a]),file=file)
""")
p.write_text(s)
