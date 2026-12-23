"""처리 결과를 저장된 답 없이 여러 번 채점: repeat.py <이름> [횟수] [id...]"""
import sys,json,os;sys.path.insert(0,'.')
from concurrent.futures import ThreadPoolExecutor
import agent,evaluate
name,n,ids=sys.argv[1],int(sys.argv[2]),sys.argv[3:]
os.environ.pop('APT_CACHE',None)
df=evaluate.load('dev');df=df[df.gold_action=='HANDLE']
if ids: df=df[df.id.isin(ids)]
g=agent.build()
def one(r):
    s=g.invoke({'question':r.question})
    if s['action']!='HANDLE': return dict(id=r.id,ok=False,why=[s['route'],s['action'],s['handoff_reasons']])
    out={k:s[k] for k in('reply','result','other_request')}
    v=evaluate.judge(r.question,out,*evaluate.conditions(r)); return dict(id=r.id,ok=v.passed,why=None if v.passed else [v.included,v.violated,v.reason,s['reply']])
rows=[r for r in df.itertuples() for _ in range(n)]
with ThreadPoolExecutor(16) as p: res=list(p.map(one,rows))
bad=[r for r in res if not r['ok']]
evaluate.stop_if_calls_failed();os.makedirs('results/repeats',exist_ok=True)
json.dump(dict(times=n,runs=len(res),passed=len(res)-len(bad),failed=bad),open(f'results/repeats/{name}.json','w'),ensure_ascii=False,indent=1)
print(len(res)-len(bad),'/',len(res))
for b in bad: print(json.dumps(b,ensure_ascii=False)[:700])
