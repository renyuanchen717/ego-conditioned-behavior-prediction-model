"""Compare A6 to A6.1 on validation only. Keep A6 on every non-vehicle."""
from a61_fit import dest,out,predictor,decode,torch,json,np,rates
from a6_eval import root,batch,partial,feature_matrix,metrics
from interaction_k12.frames import to_local
from six_eval import summarize

@torch.inference_mode()
def main():
    path=dest/'val'
    path.mkdir(exist_ok=True)
    load=lambda k:np.load(out/'val'/(k+'.npy'),mmap_mode='r')
    for k,src in [('baseline','candidate'),('native','six')]+[(x,x) for x in 'scene uid typ origin yaw valid gt'.split()]:
        link=path/(k+'.npy')
        target=out/'val'/(src+'.npy')
        if not link.exists():link.symlink_to(target.resolve())
        assert link.samefile(target)
    net=predictor(True)
    state=torch.load(dest/'candidate.pt',map_location='cpu',weights_only=True)
    assert state['name']==json.loads((dest/'hold.json').read_text())['selected']
    net.net.load_state_dict(state['joint'])
    torch.testing.assert_close(state['mat'],net.mat.cpu())
    ids=[json.loads(l)['scene'] for l in (root/'val.jsonl').open()]
    rows=[]
    for _,_,data in torch.utils.data.DataLoader(ids,batch_size=256,num_workers=10,collate_fn=partial(batch,include_ids=True)):
        n,p,o,y,t,a,g,v,c,plan,s,u=data
        f=feature_matrix(n,p,o,y,t,c,plan).cuda()
        z,q,*_=decode(net.net,net.motion,f,a.cuda(),n.cuda(),net.mat,True)
        err=metrics(z,q,g.cuda(),v.cuda())
        order=q.argsort(dim=1,descending=True,stable=True)
        pred=z.gather(1,order[:,:,None,None].expand(-1,-1,80,2))
        rows.append((s,u,to_local(plan,o[:,None],y[:,None]),pred.cpu(),err.cpu()))
    s,u,ego,pred,err=[torch.cat(v).numpy() for v in zip(*rows)]
    for k,a in [('scene',s),('uid',u)]:np.testing.assert_array_equal(a,load(k))
    non=load('typ')!=1
    prev,base=load('six'),load('candidate')
    pred[non],err[non]=prev[non],base[non]
    report=summarize(s,base.astype(float),err.astype(float))
    g,v=map(lambda k:torch.tensor(load(k)),['gt','valid'])
    for name,t in [('A6',prev),('A61',pred)]:
        report[name]=rates(torch.tensor(t[:,0]),g,v,torch.tensor(ego))
        print(name,report[name],flush=True)
    np.save(path/'six.npy',pred)
    np.save(path/'candidate.npy',err)
    (path/'comparison.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
