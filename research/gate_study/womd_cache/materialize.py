"""Copy canonical, unmodified TFRecords into physical split shards."""
import json
import os
import struct
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from features_location import OUT,ROOT


def copy_source(item):
    shard,rows=item
    local=[]
    for split in ('train','val','test'):
        entries=sorted((r for s,r in rows if s==split),key=lambda r:r['offset'])
        if not entries:continue
        path=OUT/'records'/split/(Path(shard).name+'.tfrecord')
        index=path.with_suffix('.index')
        if path.exists() and index.exists():
            local.append(len(entries));continue
        tmp=path.with_suffix('.partial')
        with (ROOT/shard).open('rb') as src,tmp.open('wb') as dst,index.with_suffix('.idxpartial').open('w') as idx:
            for row in entries:
                src.seek(row['offset']-12)
                record=src.read(row['length']+16)
                assert len(record)==row['length']+16 and struct.unpack_from('<Q',record)[0]==row['length']
                idx.write(f"{row['scene']} {dst.tell()+12} {row['length']} {row['anchor']}\n")
                dst.write(record)
        tmp.replace(path)
        index.with_suffix('.idxpartial').replace(index)
        local.append(len(entries))
    return sum(local)


if __name__=='__main__':
    by_shard=defaultdict(list)
    for split in ('train','val','test'):
        (OUT/'records'/split).mkdir(parents=True,exist_ok=True)
        for line in (OUT/(split+'.jsonl')).open():
            row=json.loads(line)
            by_shard[row['shard']].append((split,row))
    with ProcessPoolExecutor(max_workers=12) as pool:
        n=sum(pool.map(copy_source,by_shard.items()))
    assert n==json.loads((OUT/'dataset.json').read_text())['unique']
    print(n,flush=True)
