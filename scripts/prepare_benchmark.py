#!/usr/bin/env python3
"""Parse the original questions-words benchmark without changing case."""
import argparse,json,pathlib
from download_data import ROOT, RAW, BENCHMARK_URL, WORD2VEC_COMMIT, BENCHMARK_SHA256, digest

def parse_benchmark(text):
    categories=[]
    for line in text.splitlines():
        if not line.strip(): continue
        if line.startswith(': '):
            name=line[2:].strip(); categories.append({'name':name,'kind':'syntactic' if name.startswith('gram') else 'semantic','questions':[]})
        else:
            words=line.split()
            if len(words)!=4 or not categories: raise ValueError(f'Invalid benchmark line: {line}')
            categories[-1]['questions'].append(words)
    return categories

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=pathlib.Path,default=RAW/'questions-words.txt');p.add_argument('--output',type=pathlib.Path,default=ROOT/'data/prepared/benchmark.json');a=p.parse_args()
    if digest(a.input)!=BENCHMARK_SHA256:raise SystemExit('Expected the pinned original analogy benchmark; checksum differs')
    cats=parse_benchmark(a.input.read_text())
    out={'source':BENCHMARK_URL,'sourceCommit':WORD2VEC_COMMIT,'sourceSha256':digest(a.input),'license':'Apache-2.0 (original Word2Vec repository)','categories':cats,'questionCount':sum(len(c['questions']) for c in cats),'vocabularySize':len({w for c in cats for q in c['questions'] for w in q}),'convention':'Question [a,b,c,d] asks a:b :: c:d; normalized-input 3CosAdd query = unit(b)-unit(a)+unit(c); rank cosine to all selected candidates, exclude a,b,c; exact case matching, no forced uppercasing.'}
    assert out['questionCount']==19544
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,separators=(',',':')))
    print(f"Benchmark: {out['questionCount']} questions, {len(cats)} categories, {out['vocabularySize']} unique case-sensitive words")
if __name__=='__main__':main()
