"""Summarize the fixed six-prefix shadow replay. Scores were never applied."""
from pathlib import Path
import json
import csv
from box_cases import select,work
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def main():
    rows=[]
    for _,t,*_ in select():
        b='interplan80' if '-' in t else 'test14hard_reactive'
        d=work/'joint_compact_second_shadow1'/b/t
        ref=work/'joint_compact_a6_full1'/b/t
        assert (d/'prefix.ok').read_text()=='20'
        s=read(d/'steps.jsonl')
        original=read(ref/'steps.jsonl')[:20]
        alerts=read(d/'second.jsonl')
        assert len(s)==len(original)==20
        assert len({x['step'] for x in alerts})==len(alerts)
        assert [x['step'] for x in alerts]==[x['iteration'] for x in s if x['targets']>0]
        for x in alerts:
            j=x['step']
            assert x['plans']==s[j]['candidates']
            for window in ('early','mid','late'):
                count,on,index,after=x[window]
                assert 0<=count<=x['plans'] and 0<=index<x['plans']
                rows.append(dict(panel=b,token=t,step=j,window=window,plans=x['plans'],flagged=count,
                                 winner_flag=int(on),winner=x['winner'],discount_pick=index,
                                 changed=int(index!=x['winner']),after_flag=int(after),
                                 final_same_as_archive=int(all(s[j][k]==original[j][k] for k in ('brake','selected_id')))))
    dest=work/'planner_comparison_v1/second_shadow.csv'
    with dest.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for w in ('early','mid','late'):
        batch=[r for r in rows if r['window']==w]
        print(w,len(batch),{k:sum(r[k] for r in batch) for k in ('winner_flag','changed','after_flag','final_same_as_archive')},
              'variable',sum(0<r['flagged']<r['plans'] for r in batch))
if __name__=='__main__':main()
