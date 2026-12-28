import argparse
import itertools
import pickle
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from features import *


def prepare(row):
    return pickle.dumps(read_graph(row),protocol=5)


def rows_for(args):
    if args.smoke:
        first=next(iter(sorted((OUT/'index').glob('training.tfrecord-*.jsonl'))))
        for line in itertools.islice(first.open(),4):
            yield dict(json.loads(line),route=True)
        return
    for split in ['train','val','test']:
        with (OUT/(split+'.jsonl')).open() as stream:
            for line in stream:
                row=json.loads(line)
                if not cache_path(row['scene']).exists():
                    yield dict(row,route=split!='train')


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--smoke',action='store_true')
    arg.add_argument('--workers',type=int,default=12)
    args=arg.parse_args()
    torch.set_num_threads(1)
    rows=iter(rows_for(args))
    pool=ProcessPoolExecutor(max_workers=args.workers)
    queue=deque((r,pool.submit(prepare,r)) for r in itertools.islice(rows,args.workers*2))
    if not queue:return
    model=FrozenBackbone(os.environ['NDPNET_CHECKPOINT'],'cuda')
    router=None
    completed=0
    for _ in itertools.count():
        if not queue:break
        row,job=queue.popleft()
        ctx=pickle.loads(job.result())
        if row['route'] and router is None:
            sys.path.append(str(CFG/'planners/rtvg'))
            from m2i_live import RelationPredictor
            router=RelationPredictor(os.environ['M2I_CHECKPOINT'])
        x=feature(row,ctx,model,router if row['route'] else None)
        path=cache_path(row['scene']) if not args.smoke else OUT/'smoke'/(row['scene']+'.pt')
        path.parent.mkdir(exist_ok=True,parents=True)
        temp=path.with_suffix('.partial')
        torch.save(x,temp);temp.replace(path)
        completed+=1
        if args.smoke or completed%100==0:
            print(completed,row['scene'],x.get('reason','ok'),flush=True)
        nxt=next(rows,None)
        if nxt is not None:queue.append((nxt,pool.submit(prepare,nxt)))
    pool.shutdown()


if __name__=='__main__':main()
