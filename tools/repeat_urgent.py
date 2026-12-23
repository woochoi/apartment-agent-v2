# 이 폴더의 위에서 실행한다: .venv/bin/python tools/<파일>
import sys,os;sys.path.insert(0,'.')
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import agent,evaluate,llm,prompts
os.environ.pop('APT_CACHE',None);n=int(sys.argv[1])
df=evaluate.load('dev');q=[(r.id,r.question) for r in df.itertuples() if r.is_urgent and not agent.keyword_urgent(r.question)]
print('모델이 판단하는 긴급',len(q))
def one(x):
    d=llm.parse(llm.MODEL,prompts.SAFETY_GUIDE,f'민원: {x[1]}',agent.SafetyCheck);return x[0],None if d is None else (d.urgent,d.evidence)
with ThreadPoolExecutor(16) as p:R=list(p.map(one,q*n))
Q=dict(q);c=defaultdict(Counter)
for i,r in R:c[i]['실패' if r is None else r[0]]+=1
for i in c:print(i,Q[i],dict(c[i]))
print([(i,r[1]) for i,r in R if r and not r[0]][:8])
import json;evaluate.stop_if_calls_failed();json.dump({'times':n,'runs':len(R),'missed':sum(not r[0] for _,r in R if r),'by_id':{i:dict((str(k),v) for k,v in x.items()) for i,x in c.items()}},open('results/repeats/urgent.json','w'),ensure_ascii=False,indent=1)
