"""Apply shared decoder to a private, already compacted forecast adapter."""
import json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
stage=Path(sys.argv[1])
p=stage/'optimized_forecast.py'
s=p.read_text().replace('A2_all','JointTop1').replace('all576_a2_all','all576_joint')
s=s[:s.index('        self.rank=')]+'''        from joint_fast import shared
        from joint import trained,basis,dest
        self.shared=shared
        self.net=trained('joint')
        self.basis=basis()
        hashes={'joint':hashlib.sha256((dest/'joint.pt').read_bytes()).hexdigest()}
'''+s[s.index("        (self.path/'relations.json')"):]
s=s[:s.index("            n=expanded")]+'''            if reference:
                feats=feature_matrix(expanded('native'),expanded('native_prob'),expanded('origin'),
                    expanded('yaw'),expanded('types'),current.expand(b*a,-1),
                    block[:,None].expand(-1,a,-1,-1).flatten(0,1))
            else:
                feats=self.shared(v,current,block)
            ctrl,logits=self.net(feats,expanded('agent_features'))
            pick=logits.softmax(1).argmax(1)
            rows=torch.arange(b*a,device='cuda')
            if reference:
                y=(expanded('native')+interpolate(ctrl))[rows,pick]
            else:
                points=ctrl[rows,pick]
                y=v['native'][rows%a,pick]+(points.transpose(1,2).contiguous()@self.basis).transpose(1,2)
'''+s[s.index("            return y.reshape"):]
p.write_text(s.replace('a2_audit','joint_audit'))
cfg=json.loads((here/'a2.json').read_text())
cfg.update(name='all576_joint',a2_chunk=576)
(stage/'joint.json').write_text(json.dumps(cfg,indent=2))

if sys.argv[2:]==['vru']:
    cfg['name']='all576_vru'
    (stage/'joint.json').write_text(json.dumps(cfg,indent=2))
    text=p.read_text().replace('JointTop1','TypedTop1').replace('all576_joint','all576_vru')
    text=text.replace("self.net=trained('joint')","from vru_infer import Routed\n        self.net=Routed()")
    text=text.replace("        (self.path/'relations.json')","""        for folder,weight in [('vru_v1','typed'),('residual_247','rank'),('residual_247','offset')]:
            hashes[weight]=hashlib.sha256((dest.parent/folder/(weight+'.pt')).read_bytes()).hexdigest()
        (self.path/'relations.json')""")
    text=text.replace('        current=x',"""        self.net.prepare(x['types'][idx])
        if self.check:
            with (self.path/'agent_counts.jsonl').open('a') as fp:
                print(json.dumps([int((x['types'][idx]==j).sum()) for j in [1,2,3]]),file=fp)
        current=x""")
    p.write_text(text)
