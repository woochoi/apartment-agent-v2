"""분류·긴급·넘기기를 저장된 답 없이 여러 번: gate_repeat.py <이름> <횟수> [router]"""
import sys,json,os;sys.path.insert(0,'.')
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import evaluate,llm,routers
os.environ.pop('APT_CACHE',None)
name,n=sys.argv[1],int(sys.argv[2]);router=sys.argv[3] if len(sys.argv)>3 else 'llm'
df=evaluate.load('dev');rows=[r for r in df.itertuples() for _ in range(n)]
with ThreadPoolExecutor(20) as p: S=list(p.map(lambda r:evaluate.decide_action(r.question,routers.ROUTERS[router],llm.CONF_THRESHOLD),rows))
bad=defaultdict(list);act=rt=rn=um=uf=0
for r,s in zip(rows,S):
    u=r.kind in('urgent','hidden_urgent');a=s['action']==r.gold_action;act+=a;um+=u and not s['urgent'];uf+=(not u) and s['urgent']
    routed=r.kind not in evaluate.NOT_ROUTED;rn+=routed;ok=s['route']==r.gold_route;rt+=routed and ok
    if not a or (routed and not ok) or u!=s['urgent']: bad[r.id].append([r.gold_route,s['route'],round(s['confidence'],2),s['action'],s['urgent'],s['handoff_reasons']])
conf={k:sorted(round(s['confidence'],2) for r,s in zip(rows,S) if (r.kind=='ambiguous')==(k=='ambiguous') and r.gold_action!='OUT_OF_SCOPE')[-6 if k=='ambiguous' else 0:][:6] for k in('ambiguous','other')}
out=dict(router=router,times=n,runs=len(rows),action_right=act,route_right=f'{rt}/{rn}',urgent_missed_runs=um,false_alarm_runs=uf,confidence_edge=conf,wrong=bad)
evaluate.stop_if_calls_failed();os.makedirs('results/repeats',exist_ok=True);json.dump(out,open(f'results/repeats/{name}.json','w'),ensure_ascii=False,indent=1)
q=df.set_index('id').question
print({k:v for k,v in out.items() if k!='wrong'})
for i,v in bad.items(): print(i,q[i][:45],len(v),v[0])
