"""Function-level generation profile on recorded development inputs (CPU-contended)."""
import os,json,io,collections,collections.abc,cProfile,pstats
from pathlib import Path
import numpy as np
collections.Generator=collections.abc.Generator;np.bool=np.bool_
import bootstrap,torch
torch.storage._load_from_bytes=lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
from research_planner import ResearchPlanner
from nuplan.planning.simulation.simulation_log import SimulationLog
root=bootstrap.REPO/'outputs/research/dev13_adaptive_balanced4';results=[]
for token in ['95cfa74b1fcb54d3','71defab6a2b25352','9ba961ad7d17532f']:
 scenario=root/token;log=SimulationLog.load_data(next(scenario.glob('simulation_log/**/*.msgpack.xz')))
 config=json.loads((root/'config.json').read_text());config['prediction']='cv';file=bootstrap.OUTPUT/'config.json';file.write_text(json.dumps(config));os.environ['RESEARCH_CONFIG']=str(file)
 planner=ResearchPlanner();planner.initialize(log.planner.init)
 for sample in log.simulation_history.data[:5]:planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
 profiler=cProfile.Profile();profiler.enable()
 for sample in log.simulation_history.data[5:10]:planner.generate(sample.ego_state,sample.observation,sample.traffic_light_status)
 profiler.disable();profiler.dump_stats(str(bootstrap.OUTPUT/(token+'.prof')))
 stats=pstats.Stats(profiler);entries=[]
 for (file,line,name),(primitive,calls,self_time,cumulative,callers) in stats.stats.items():entries.append(dict(file=file,line=line,name=name,calls=calls,self_s=self_time,cumulative_s=cumulative))
 results.append(dict(token=token,steps=5,top_self=sorted(entries,key=lambda x:x['self_s'],reverse=True)[:25],top_cumulative=sorted(entries,key=lambda x:x['cumulative_s'],reverse=True)[:25]))
 (bootstrap.OUTPUT/'generation_profile.json').write_text(json.dumps(dict(scope='Three recorded development scenes, five generation steps each after five warmup steps. CPU contended; function attribution only, not isolated planner latency.',results=results),indent=2)+'\n')
 print(token,[(x['name'],round(x['self_s'],3)) for x in results[-1]['top_self'][:5]],flush=True)
