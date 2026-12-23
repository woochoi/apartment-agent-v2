# 이 폴더의 위에서 실행한다: .venv/bin/python tools/<파일>
import sys,time,json;sys.path.insert(0,'.')
import agent,evaluate
df=evaluate.load('dev').set_index('id').question
g=agent.build();T=[]
for i in ['A003','A008','A018','A025','B004','B007','B009','B024','A057','A038']:
    t=time.perf_counter();g.invoke({'question':df[i]});T.append(round(time.perf_counter()-t,1))
print(sys.argv[1],'평균',round(sum(T)/len(T),1),T)
