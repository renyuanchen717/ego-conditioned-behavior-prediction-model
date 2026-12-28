"""Frozen A6 residual Top-2 as a separate proximity alert, leaving Top-1 untouched."""
from val_top1 import root,torch,json,batch,feature_matrix,interpolate,Routed,to_local,partial,np,Path
from a6_eval import predictor
from lane_model import dataset
from joint import expand
dest=Path(__file__).resolve().parents[4]/'A576work/planner_comparison_v1'
windows=[(0,30),(30,50),(50,80)]

def compute(net,a2,n,f,a,g,v,ego):
    z,l=net.net(f,a)
    probs=l.softmax(1)
    ix=probs.argsort(dim=1,descending=True,stable=True)[:,:2]
    rows=torch.arange(len(n),device=n.device)[:,None]
    y=n[rows,ix]+expand(z[rows,ix],net.mat)
    b=(f[:,:,0]+a2.rank(f,a).squeeze(-1)).softmax(1).argmax(1)
    ar=rows[:,0]
    ref=n[ar,b]+interpolate(a2.offset(f,a))[ar,b]
    paths=torch.cat((g[:,None],ref[:,None],y),1)
    near=(paths-ego[:,None]).norm(dim=-1)<=4
    data=[]
    for l,h in windows:
        eligible=v.all(1)&~near[:,0,:l].any(-1)
        data.append(torch.stack([eligible,*near[:,:,l:h].any(-1).unbind(1),probs[ar,ix[:,1]]],1))
    return torch.stack(data,1).cpu().numpy(),y[:,0]

def run(data,cut=None):
    res={}
    for j,(l,h) in enumerate(windows):
        valid,g,a2,top,other,p=data[:,j].T
        pos=(valid*g)>0
        neg=(valid*(1-g))>0
        extra=(other>0)&(top==0)
        key=f'{l}_{h}'
        if cut is None:
            budget=max(0,int(((a2-top)*neg).sum()))
            values=np.sort(p[extra&neg])[::-1]
            th=float(values[budget]) if len(values)>budget else 0.
        else:th=cut[key]['threshold']
        row=res[key]={'threshold':th,'positive':int(pos.sum()),'negative':int(neg.sum())}
        for k,alarm in [('A2',a2>0),('A6',top>0),('alert',(top>0)|(extra&(p>th))),('both',(top>0)|extra)]:
            row[k]=[int((~alarm&pos).sum()),int((alarm&neg).sum())]
    return res

@torch.inference_mode()
def main():
    net,a2=predictor(True),Routed()
    d=dataset('train')
    ego=torch.from_numpy(np.load(root/'gate_study/a61_v1/ego.npy')).cuda()
    ix=np.load(root/'gate_study/a6_v1/ids.npz')
    for k in ['scene','uid']:np.testing.assert_array_equal(d[k].cpu().numpy(),ix[k])
    inputs=(d['native'],d['features'],d['agent'],d['gt'],d['valid'],ego)
    arr=np.concatenate([compute(net,a2,*(x[i] for x in inputs))[0] for i in torch.arange(len(ego)).split(2048)])
    hold=d['scene'].cpu().numpy()%10==0
    fit=run(arr[~hold])
    results={'fit_vehicle':fit,'hold_vehicle':run(arr[hold],fit)}
    print(results,flush=True)
    del d,inputs,ego
    ids=[json.loads(l)['scene'] for l in (root/'val.jsonl').open()]
    base=root/'gate_study/a6_v1/val'
    top=np.load(base/'six.npy',mmap_mode='r')
    rows=[]
    i=0
    for _,_,data in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=8,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,c,plan,s,u=data
        f=feature_matrix(n,p,o,y,t,c,plan)
        r,z=compute(net,a2,*(q.cuda() for q in (n,f,a,g,v,to_local(plan,o[:,None],y[:,None]))))
        np.testing.assert_allclose(z.cpu().numpy(),top[i:i+len(n),0],atol=1e-5,rtol=1e-5)
        rows.append((r,t.numpy(),s.numpy(),u.numpy()))
        i+=len(n)
    r,t,s,u=map(np.concatenate,zip(*rows))
    for k,x in [('scene',s),('uid',u)]:np.testing.assert_array_equal(x,np.load(base/(k+'.npy')))
    for label,mask in [('all',t>0),('vehicle',t==1),('pedestrian',t==2),('cyclist',t==3)]:
        results['val_'+label]=run(r[mask],fit)
    ref=json.loads((dest/'val_top1.json').read_text())
    for k,v in results['val_all'].items():
        for name in ['A2','A6']:
            assert v[name]==[ref['all'][name][k][field] for field in ('miss','fp')]
    (dest/'second_mode.json').write_text(json.dumps(results,indent=2))
    print(results['val_all'],flush=True)
if __name__=='__main__':main()
