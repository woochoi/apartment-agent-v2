# 이 폴더의 위에서 실행한다: .venv/bin/python tools/<파일>
import sys,json,os;sys.path.insert(0,'.')
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import agent,evaluate,llm,routers
os.environ.pop('APT_CACHE',None);N=2
df=evaluate.load('dev');rows=[r for r in df.itertuples() for _ in range(N)]
job=[(k,r) for k in('safety','flags','llm','decision') for r in rows]
def do(x):
    k,r=x;st={'question':r.question}
    return agent.safety(st) if k=='safety' else agent.handoff_check(st) if k=='flags' else routers.ROUTERS[k](st)
with ThreadPoolExecutor(24) as p:R=list(p.map(do,job))
n=len(rows);saf,fl,L,D=R[:n],R[n:2*n],R[2*n:3*n],R[3*n:]
U=[routers.rule_classify({'question':r.question}) for r in rows]
def vote(u,l,d):
    c=Counter(o['route'] for o in(u,l,d));t,k=c.most_common(1)[0];rt=t if k>1 else l['route'];return dict(route=rt,confidence=sum(o['route']==rt for o in(u,l,d))/3)
O={'rule':U,'llm':L,'decision':D,'vote':[vote(*x) for x in zip(U,L,D)],'mixed':[dict(route=l['route'],confidence=min(d['confidence'],1)) for l,d in zip(L,D)],
'agree':[dict(route=l['route'],confidence=l['confidence'] if l['route']==d['route'] else 0) for l,d in zip(L,D)]}
import pandas as pd
base=pd.concat([df]*1).loc[df.index.repeat(N)].reset_index(drop=True);out={}
for k,o in O.items():
    b=base.assign(route=[x['route'] for x in o]);s=evaluate.route_scores(b);print(f"\n{k}: 정확도 {s['correct']}/{s['n']} F1 {s['macro_f1']:.3f}");out[k]=dict(correct=s['correct'],n=s['n'],macro_f1=round(s['macro_f1'],3),by_threshold={})
    for t in(.3,.4,.5,.6,.7,.8,.9,.95):
        g=agent.make_gate(t);ac=[g({**a,**f,**x,'question':''})['action'] for a,f,x in zip(saf,fl,o)]
        q=evaluate.action_scores(b.assign(action=ac,urgent=[a['urgent'] for a in saf]))
        out[k]['by_threshold'][t]={m:q[m] for m in('action_accuracy','ambiguous_handed_off','handoff_false_rate')}
        print(t,round(q['action_accuracy'],3),q['ambiguous_handed_off'],round(q['handoff_false_rate'],3),end=' | ')
print();print('긴급 놓침',sum(r.kind in('urgent','hidden_urgent') and not a['urgent'] for r,a in zip(rows,saf)))
from collections import defaultdict
w=defaultdict(list)
for r,l,d in zip(rows,L,D):
    if r.kind=='ambiguous' or (r.kind not in evaluate.NOT_ROUTED and (l['route']!=r.gold_route or d['route']!=r.gold_route)) or (r.gold_action=='HANDLE' and min(l['confidence'],d['confidence'])<.7): w[r.id,r.kind,r.gold_route].append((l['route'],round(l['confidence'],2),d['route'],round(d['confidence'],2)))
for k,v in w.items(): print(*k,v)
evaluate.stop_if_calls_failed();os.makedirs('results/repeats',exist_ok=True);json.dump(out,open('results/repeats/routers.json','w'),ensure_ascii=False,indent=1)
