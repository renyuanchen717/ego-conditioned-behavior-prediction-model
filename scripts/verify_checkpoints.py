import hashlib,json,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--ndpnet',type=Path,required=True);p.add_argument('--m2i',type=Path,required=True);a=p.parse_args()
expected={'ndpnet':'c437f3148045b6391a030104bf16005e2d41bee2bb208382fe44fed62413335a','m2i':'f8ee2780db3129b0fb1afeba98ece25955e262317633018a39fadcdea6039107'}
for k in expected:assert hashlib.sha256(getattr(a,k).read_bytes()).hexdigest()==expected[k],k+' checkpoint mismatch'
for v in json.loads((R/'checkpoints/manifest.json').read_text()).values():assert hashlib.sha256((R/v['file']).read_bytes()).hexdigest()==v['sha256']
print('All checkpoint hashes match the evaluated artifacts.')
