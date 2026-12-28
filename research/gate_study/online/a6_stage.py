"""Freeze A6 Top-1 and interleave both official manifests."""
import json,sys
from pathlib import Path
stage=Path(sys.argv[1])
p=stage/'optimized_forecast.py'
s=p.read_text().replace('JointTop1','A6Top1').replace('all576_joint','all576_a6')
s=s[:s.index('        from joint import trained')]+'''        from joint import Joint
        self.shared=shared
        weight=Path(__file__).with_name('candidate.pt')
        state=torch.load(weight,map_location='cpu',weights_only=True)
        assert state['name']=='combined8'
        self.net=Joint()
        self.net.load_state_dict(state['joint'])
        self.net.cuda().eval().requires_grad_(False)
        self.basis=state['mat'].cuda()
        hashes={'A6':hashlib.sha256(weight.read_bytes()).hexdigest()}
'''+s[s.index("        (self.path/'relations.json')"):]
assert s.count('interpolate(ctrl)')==1
p.write_text(s.replace("y=(expanded('native')+interpolate(ctrl))","from joint import expand\n                y=(expanded('native')+expand(ctrl,self.basis))"))
cfg=stage/'joint.json'
cfg.write_text(cfg.read_text().replace('all576_joint','all576_a6'))
launch=stage/'launch.py'
s=launch.read_text().replace('signature=None',"""import hashlib
signature=hashlib.sha256((root/'SHA256SUMS').read_bytes()).hexdigest()""")
s=s.replace('def run(job):',"""left,right=jobs[:80],jobs[80:]
jobs=[j for i,a in enumerate(left) for j in [a,*right[i*272//80:(i+1)*272//80]]]
assert len(jobs)==352
def run(job):""")
launch.write_text(s)
