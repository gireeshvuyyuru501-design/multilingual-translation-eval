import math, random, statistics, hashlib, json, sqlite3, tempfile, pathlib, collections, time, heapq, re, itertools, hmac
from statistics import mean, median

def result(metrics, chart, points, columns, rows, note):
    return dict(metrics=metrics, chart=chart, points=points, columns=columns, rows=rows, note=note)
def pct(x): return f'{100*x:.1f}%'
def f(x): return f'{x:.3f}'
def mae(a,b): return mean(abs(x-y) for x,y in zip(a,b))
def accuracy(a,b): return mean(x==y for x,y in zip(a,b))
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def percentile(a,q): return sorted(a)[min(len(a)-1,max(0,math.ceil(q*len(a))-1))]

def run(s):
    refs=['the train arrives at noon','please close the door','we need clean water today','the meeting starts tomorrow','the weather is warm today','your order is ready','the report is accurate','turn left at the station'];hyps=['the train arrives at noon','please shut the door','we need water today','meeting starts tomorrow','the weather is hot today','your order is ready','the report is correct','turn right at the station'];
    if s==2:hyps[1]=refs[1];hyps[3]=refs[3]
    if s==3:hyps=refs[:]
    rows=[];points=[]
    for i,(ref,hyp) in enumerate(zip(refs,hyps)):
        a=ref.split();b=hyp.split();counts=collections.Counter(a)&collections.Counter(b);p=sum(counts.values())/len(b);rec=sum(counts.values())/len(a);score=2*p*rec/max(1e-9,p+rec);rows.append((i+1,ref,hyp,pct(score),'Exact' if ref==hyp else 'Review'));points.append((str(i+1),100,100*score))
    assert len(rows)==len(refs)
    return result([('Sentence pairs',str(len(rows)),'Synthetic English reference pairs'),('Token F1',pct(mean(x[2]/100 for x in points)),'Unigram overlap'),('Exact matches',str(sum(a==b for a,b in zip(refs,hyps))),'Reference equality'),('Evaluation','Lexical only','No translation model')],('Per-sentence token F1 (%)','Exact target','Candidate'),points,['ID','Reference','Candidate','Token F1','Status'],rows,'Reference/candidate evaluation fixture; not multilingual model inference, BLEU or sacreBLEU. Word overlap can miss semantic contradictions.')
