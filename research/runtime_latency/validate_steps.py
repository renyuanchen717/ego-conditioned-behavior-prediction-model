"""Summarize aligned closed-loop prefixes. Exclude warm-up and cProfile tick in both arms."""
import argparse, json
from pathlib import Path
import numpy as np

def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]

def summary(reference, variant):
    base_times, times, all_scores, candidate_counts = [], [], [], []
    mismatches = dict(selected=0, trajectory=0, candidates=0, nearfield_cv_safe=0,
                      multi_metrics=0, collision_times_s=0, ttc_times_s=0, ranking=0)
    modules = {}
    n = 0
    for token in sorted(p.name for p in variant.iterdir() if p.is_dir()):
        dirs = [root/token for root in (reference, variant)]
        for d in dirs:
            assert (d/'complete.json').is_file(), d
        baseline, test = [rows(d/'steps.jsonl') for d in dirs]
        b, t = [rows(d/'end_to_end.jsonl') for d in dirs]
        assert len(baseline)==len(test)==len(b)==len(t)
        for i, (x,y) in enumerate(zip(baseline,test)):
            assert x['iteration']==y['iteration']==i
            n+=1
            for key in mismatch_keys:
                mismatches[key]+=int(x.get(key)!=y.get(key))
            mismatches['trajectory']+=int(b[i]['trajectory']!=t[i]['trajectory'])
            if len(x['scores'])==len(y['scores']):
                all_scores.append(float(np.max(abs(np.array(x['scores'])-y['scores']))))
                mismatches['ranking']+=int(not np.array_equal(np.argsort(-np.array(x['scores']),kind='stable'),np.argsort(-np.array(y['scores']),kind='stable')))
            if i>=5 and i!=6:
                base_times.append(b[i]['seconds']);times.append(t[i]['seconds'])
                candidate_counts.append(y['candidates'])
                for k,v in y['timing'].items():modules[k]=modules.get(k,0)+v
                modules['prior_and_callback_remainder']=modules.get('prior_and_callback_remainder',0)+t[i]['seconds']-sum(y['timing'].values())
    def stats(x):
        return dict(zip(['mean','median','p90','p95','p99','max'],map(float,[np.mean(x),*np.percentile(x,[50,90,95,99]),max(x)])))
    a,c=stats(base_times),stats(times)
    return dict(steps=n,timed=len(times),reference=a,variant=c,speedup={k:a[k]/c[k] for k in a},mismatches=mismatches,max_score_error=max(all_scores),mean_candidates=np.mean(candidate_counts),modules_s={k:v/len(times) for k,v in modules.items()})
mismatch_keys=('selected','candidates','nearfield_cv_safe','multi_metrics','collision_times_s','ttc_times_s')
if __name__=='__main__':
    import sys
    print(json.dumps(summary(*map(Path,sys.argv[1:])),indent=2))
