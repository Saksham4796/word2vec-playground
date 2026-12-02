#!/usr/bin/env python3
"""Select exactly the first 20,000 whitespace-delimited Text8 tokens."""
import argparse, collections, hashlib, json, pathlib, zipfile
from download_data import ROOT, RAW, TEXT8_URL, digest
TOKEN_COUNT=20000
TEXT8_MD5='3bea1919949baf155f99411df5fada7e'
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=pathlib.Path,default=RAW/'text8.zip'); p.add_argument('--output',type=pathlib.Path,default=ROOT/'data/prepared/text8.json'); a=p.parse_args()
    with zipfile.ZipFile(a.input) as z:
        raw=z.read('text8')
    assert len(raw)==100000000, 'Unexpected Text8 byte length'
    assert hashlib.md5(raw).hexdigest()==TEXT8_MD5, 'Text8 differs from the author-published checksum'
    # A prefix > 20,000 words; the entire text is not split into millions of Python objects.
    tokens=raw[:1000000].decode('ascii').split()[:TOKEN_COUNT]
    assert len(tokens)==TOKEN_COUNT and all(w.isalpha() and w.islower() for w in tokens)
    counts=collections.Counter(tokens)
    out={'id':'text8-prefix-20000-v1','name':'Text8 · first 20,000 tokens','tokens':tokens,'counts':dict(sorted(counts.items(),key=lambda x:(-x[1],x[0]))),'tokenCount':len(tokens),'vocabularySize':len(counts),'source':TEXT8_URL,'sourceDescription':'Matt Mahoney Text8, filtered English Wikipedia dump of 2006-03-03. Original Word2Vec demo corpus.','selection':'First 20,000 whitespace-delimited tokens, in original order, starting at token 0; no additional normalization, shuffling, stopword removal or sentence segmentation. Minimum frequency and subsampling are training-time controls.','sourceMd5':TEXT8_MD5,'sourceSha256':hashlib.sha256(raw).hexdigest(),'archiveSha256':digest(a.input),'tokensSha256':hashlib.sha256(' '.join(tokens).encode()).hexdigest(),'license':'Wikipedia-derived text; historic GFDL provenance, see DATA_PROVENANCE.md and bundled notices. Text8 distributor does not publish a separate corpus license.','attribution':'Wikipedia contributors; Text8 preprocessing by Matt Mahoney. Prefix selection and JSON formatting by Word2Vec Playground.'}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,separators=(',',':')))
    print(json.dumps({k:v for k,v in out.items() if k not in ('tokens','counts')},indent=2))
if __name__=='__main__':main()
