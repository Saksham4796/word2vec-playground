#!/usr/bin/env python3
"""Recompute all original analogy benchmark questions over the exact subset."""
import argparse,json,pathlib,time
import numpy as np
from download_data import ROOT,digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch-size',type=int,default=128);a=p.parse_args()
    if not 1<=a.batch_size<=512:raise SystemExit('batch-size must be 1..512')
    started=time.perf_counter();path=ROOT/'data/prepared';m=json.loads((path/'manifest.json').read_text());vocab=json.loads((path/'vocab.json').read_text());index={w:i for i,w in enumerate(vocab)}
    x=np.frombuffer(b''.join((path/c['file']).read_bytes() for c in m['chunks']),dtype='<f4').reshape(50000,300).astype('f8');x/=np.linalg.norm(x,axis=1)[:,None]
    benchmark=json.loads((path/'benchmark.json').read_text());overall=[];counts={};categories=[]
    for cat in benchmark['categories']:
        records=[{'question':q,'eligible':all(w in index for w in q),'top':[]} for q in cat['questions']]
        eligible=[r for r in records if r['eligible']]
        for start in range(0,len(eligible),a.batch_size):
            batch=eligible[start:start+a.batch_size];inputs=np.array([[index[w] for w in r['question']] for r in batch]);q=x[inputs[:,1]]-x[inputs[:,0]]+x[inputs[:,2]];q/=np.linalg.norm(q,axis=1)[:,None]
            scores=q@x.T
            for j,r in enumerate(batch):
                scores[j,inputs[j,:3]]=-np.inf
                guess=np.argpartition(-scores[j],4)[:5]; cutoff=np.min(scores[j,guess]); ties=np.flatnonzero(scores[j]>=cutoff);guess=ties[np.lexsort((ties,-scores[j,ties]))[:5]]
                r['top']=[{'word':vocab[i],'score':float(scores[j,i])} for i in guess]; r['top1']=r['top'][0]['word']==r['question'][3];r['top5']=any(w['word']==r['question'][3] for w in r['top'])
        n=len(eligible);correct1=sum(r['top1'] for r in eligible);correct5=sum(r['top5'] for r in eligible)
        summary={'name':cat['name'],'kind':cat['kind'],'questions':len(records),'eligible':n,'excluded':len(records)-n,'coverage':n/len(records),'correct1':correct1,'correct5':correct5,'top1':correct1/n if n else None,'top5':correct5/n if n else None,'results':records};categories.append(summary)
        print(f"{cat['name']}: {correct1}/{n} top1 ({100*correct1/n:.2f}%)",flush=True)
    def total(cats):
        n=sum(c['eligible'] for c in cats);alln=sum(c['questions'] for c in cats);c1=sum(c['correct1'] for c in cats);c5=sum(c['correct5'] for c in cats)
        return {'questions':alln,'eligible':n,'excluded':alln-n,'coverage':n/alln if alln else None,'correct1':c1,'correct5':c5,'top1':c1/n if n else None,'top5':c5/n if n else None}
    out={'format':'word2vec-benchmark-results-v1','vectorsSha256':m['vectorsSha256'],'vocabularyCount':50000,'dimensions':300,'convention':benchmark['convention'],'implementation':'NumPy float64 on original float32 vectors; exact full-subset cosine scores; unit(b)-unit(a)+unit(c); exclude a,b,c; case-sensitive; ties sorted by original subset index.','summary':total(categories),'semantic':total([c for c in categories if c['kind']=='semantic']),'syntactic':total([c for c in categories if c['kind']=='syntactic']),'categories':categories,'seconds':round(time.perf_counter()-started,3)}
    outpath=path/'benchmark-results.json';outpath.write_text(json.dumps(out,separators=(',',':'),allow_nan=False));m['files'][outpath.name]={'bytes':outpath.stat().st_size,'sha256':digest(outpath)};m['benchmark']['precomputedResults']=outpath.name;m['benchmark']['summary']=out['summary'];m['text8']['jsonSha256']=digest(path/'text8.json');(path/'manifest.json').write_text(json.dumps(m,separators=(',',':')));print(json.dumps({k:v for k,v in out.items() if k!='categories'},indent=2))
if __name__=='__main__':main()
