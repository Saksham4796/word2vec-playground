#!/usr/bin/env python3
"""Memory-bounded deterministic extraction of original 300D Google News vectors.
Never trains, rounds, normalizes, or changes the selected float32 vector bytes.
"""
from __future__ import annotations
import argparse, gzip, hashlib, io, json, pathlib, re, struct, sys, time
import numpy as np
from download_data import ROOT, RAW, MODEL_URL, MODEL_MD5, MODEL_SIZE, digest
SIZE=50000; DIM=300; CHUNK_ROWS=12500
ORIGINAL_UNCOMPRESSED_SHA256="6cb30ecf940501bdb0a0b2921562d4008ab3e461c342b44b48f801211f9c0f8e"
VALID_FILL=re.compile(r"[A-Za-z][A-Za-z0-9_.'\-]{0,79}\Z")


def json_write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')


def iter_original(path):
    """Stream original binary records; retain raw vector bytes exactly."""
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rb') as gz:
        f=io.BufferedReader(gz,buffer_size=4*1024*1024)
        header=f.readline().split()
        if header!=[b'3000000',b'300']: raise ValueError(f'Expected original 3000000 × 300 model; got {header!r}')
        for i in range(3000000):
            word=bytearray()
            while True:
                c=f.read(1)
                if not c: raise ValueError(f'Truncated model at row {i}')
                if c==b' ' and word: break
                if c in (b'\n',b'\r') and not word: continue
                word.extend(c)
                if len(word)>10000: raise ValueError('Malformed vocabulary token')
            raw=f.read(DIM*4)
            if len(raw)!=DIM*4: raise ValueError(f'Truncated vector at row {i}')
            try: w=word.decode('utf8')
            except UnicodeDecodeError: w=None
            yield i,w,raw
        # Consume through the gzip trailer to force CRC32/length validation.
        if f.read().strip(): raise ValueError('Unexpected non-whitespace data after final vector')


def pca(vectors):
    x=vectors.astype(np.float64)
    mean=x.mean(axis=0); x-=mean
    cov=x.T@x/(len(x)-1)
    eigval,eigvec=np.linalg.eigh(cov)
    ids=np.argsort(eigval)[::-1][:3]
    basis=eigvec[:,ids].T
    # Sign ambiguity resolved deterministically: largest absolute loading is positive.
    for row in basis:
        if row[np.argmax(np.abs(row))]<0: row*=-1
    xyz=x@basis.T
    return {'method':'PCA','fit':'All 50,000 original raw vectors, mean centered; no input normalization. Float64 covariance eigendecomposition.','coordinates':xyz.tolist(),'components':basis.tolist(),'mean':mean.tolist(),'explainedVariance':(eigval[ids]/eigval.sum()).tolist(),'eigenvalues':eigval[ids].tolist(),'signConvention':'Largest absolute loading on each component is positive.','dimensions':3,'count':len(vectors)}


def fixtures(vocab,vectors):
    x=vectors.astype(np.float64); norms=np.linalg.norm(x,axis=1); unit=x/norms[:,None]; index={w:i for i,w in enumerate(vocab)}
    def top(q,exclude=(),k=10):
        q=q/np.linalg.norm(q); s=unit@q
        for w in exclude:s[index[w]]=-np.inf
        ids=np.lexsort((np.arange(len(s)),-s))[:k]
        return [{'word':vocab[i],'score':float(s[i])} for i in ids]
    pairs=[('cat','dog'),('king','queen'),('Paris','France'),('apple','orange'),('computer','software'),('doctor','nurse'),('happy','sad'),('walk','walking'),('France','Germany'),('good','bad')]
    analogies=[('king','man','woman'),('Paris','France','Germany'),('Rome','Italy','Japan'),('walking','walk','swim'),('better','good','bad'),('queen','woman','man'),('Berlin','Germany','France'),('cats','cat','dog'),('bigger','big','small'),('doctor','man','woman')]
    out={'implementation':'Independent NumPy float64 arithmetic on unchanged float32 input; full exact 50,000-entry candidate scan; index-order tie break.','similarities':[],'neighbors':[],'analogies':[]}
    for a,b in pairs:
        if a in index and b in index:out['similarities'].append({'a':a,'b':b,'cosine':float(unit[index[a]]@unit[index[b]]),'euclidean':float(np.linalg.norm(x[index[a]]-x[index[b]]))})
    for w in ['cat','king','France','computer','apple']:
        out['neighbors'].append({'word':w,'top':top(x[index[w]],[w])})
    for a,b,c in analogies:
        if all(w in index for w in (a,b,c)):
            for normalized in (False,True):
                ar=unit if normalized else x
                q=ar[index[a]]-ar[index[b]]+ar[index[c]]
                out['analogies'].append({'a':a,'b':b,'c':c,'normalized':normalized,'top':top(q,[a,b,c]),'query':q.tolist()})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=pathlib.Path,default=RAW/'GoogleNews-vectors-negative300.bin.gz')
    p.add_argument('--output',type=pathlib.Path,default=ROOT/'data/prepared')
    p.add_argument('--original-sha256',help='For a separately obtained original .bin or .bin.gz: require this SHA256, record supplied provenance. Default insists on Gensim mirror MD5.')
    a=p.parse_args(); started=time.perf_counter(); out=a.output; out.mkdir(parents=True,exist_ok=True)
    if not a.model.exists(): raise SystemExit('Original Google News file missing. Run scripts/download_data.py or pass --model to your local original file.')
    source_sha=digest(a.model)
    source_md5=digest(a.model,'md5')
    if a.original_sha256:
        if source_sha!=a.original_sha256: raise SystemExit('Source SHA256 mismatch')
        canonical=hashlib.sha256()
        opener=gzip.open if str(a.model).endswith('.gz') else open
        with opener(a.model,'rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):canonical.update(block)
        if canonical.hexdigest()!=ORIGINAL_UNCOMPRESSED_SHA256:raise SystemExit('File contents differ from the authenticated original Google News binary. Alternative embedding models are not supported.')
    elif source_md5!=MODEL_MD5 or a.model.stat().st_size!=MODEL_SIZE:
        raise SystemExit('Source does not match Gensim-published original model checksum. Do not substitute other embeddings.')
    print('Source checksum verified; scanning 3,000,000 records.',flush=True)
    benchmark=json.loads((out/'benchmark.json').read_text()); curated=json.loads((ROOT/'data/curated-vocabulary.json').read_text())
    benchmark_words={w for c in benchmark['categories'] for q in c['questions'] for w in q}
    curated_words={w for words in curated.values() for w in words}
    priority=benchmark_words|curated_words
    earliest={}; found={}
    for i,w,raw in iter_original(a.model):
        if w in priority and w not in found:found[w]=(i,raw)
        if w and len(earliest)<SIZE and w not in earliest and VALID_FILL.fullmatch(w): earliest[w]=(i,raw)
        if (i+1)%500000==0: print(f'Scanned {i+1:,}; found {len(found)}/{len(priority)} priority entries',flush=True)
    chosen=dict(found)
    for w,pair in earliest.items():
        if len(chosen)>=SIZE:break
        if w not in chosen: chosen[w]=pair
    assert len(chosen)==SIZE
    rows=sorted(chosen.items(),key=lambda item:item[1][0])
    vocab=[w for w,_ in rows]; indices=[r[0] for _,r in rows]
    raw=b''.join(r[1] for _,r in rows); v=np.frombuffer(raw,dtype='<f4').reshape(SIZE,DIM)
    assert np.isfinite(v).all() and (np.linalg.norm(v.astype('f8'),axis=1)>0).all()
    assert len(set(vocab))==SIZE
    vsha=hashlib.sha256(raw).hexdigest(); rowsha=[hashlib.sha256(r[1]).hexdigest() for _,r in rows]
    json_write(out/'vocab.json',vocab)
    print('Computing exact global PCA (float64, original raw vectors).',flush=True)
    projection=pca(v); json_write(out/'projection.json',projection)
    category_by_word={w:cat for cat,words in curated.items() for w in words if w in chosen}
    json_write(out/'metadata.json',{'categoryByWord':category_by_word,'categories':{c:[w for w in words if w in chosen] for c,words in curated.items()},'originalIndices':indices,'priorityWords':sorted(found),'missingPriorityWords':sorted(priority-set(found))})
    chunks=[]
    for j,start in enumerate(range(0,SIZE,CHUNK_ROWS)):
        name=f'vectors-{j:03d}.bin';chunk=raw[start*DIM*4:(start+CHUNK_ROWS)*DIM*4];(out/name).write_bytes(chunk)
        chunks.append({'file':name,'path':name,'offset':start,'count':min(CHUNK_ROWS,SIZE-start),'bytes':len(chunk),'byteLength':len(chunk),'sha256':hashlib.sha256(chunk).hexdigest()})
    header={'format':'word2vec-playground-v1','sourceModel':'GoogleNews-vectors-negative300','vocabulary':vocab,'dimensions':DIM,'count':SIZE,'projection':projection,'vectorsSha256':vsha,'categoryByWord':category_by_word,'sourceSha256':source_sha,'redistribution':'Unverified; local use/import only. This is not a license grant.'}
    hb=json.dumps(header,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
    with open(out/'google-news.w2v','wb') as f:f.write(struct.pack('<I',len(hb)));f.write(hb);f.write(raw)
    print('Computing independent Python reference cases.',flush=True)
    fx=fixtures(vocab,v);fx['vectorsSha256']=vsha;json_write(out/'reference-results.json',fx)
    json_write(out/'preservation.json',{'sourceSha256':source_sha,'vectorsSha256':vsha,'originalIndices':indices,'originalRowSha256':rowsha,'method':'SHA256 of original 1200 raw bytes per selected row, computed during streaming before any numerical interpretation. Compare each prepared row byte-for-byte/digest; verify_original.py can independently rescan source.'})
    eligible={c['name']:sum(all(w in chosen for w in q) for q in c['questions']) for c in benchmark['categories']}
    corpus=json.loads((out/'text8.json').read_text())
    manifest={'format':'word2vec-playground-manifest-v1','model':'GoogleNews-vectors-negative300','sourceModel':'GoogleNews-vectors-negative300','count':SIZE,'vocabularyCount':SIZE,'dimensions':DIM,'dtype':'float32','byteOrder':'little-endian','vectorBytes':len(raw),'vectorsSha256':vsha,'chunks':chunks,'vocabulary':'vocab.json','projection':'projection.json','metadata':'metadata.json','importFile':'google-news.w2v','source':{'url':MODEL_URL,'upstream':'https://code.google.com/archive/p/word2vec/','mirror':'Gensim data (maintainer-distributed Google News Word2Vec model)','originalCount':3000000,'dimensions':DIM,'trainingCorpus':'Google News; approximately 100 billion words','bytes':a.model.stat().st_size,'md5':source_md5,'sha256':source_sha,'uncompressedSha256':ORIGINAL_UNCOMPRESSED_SHA256,'publishedMirrorMd5':MODEL_MD5,'integrity':'Downloaded mirror size and published MD5 verified; local SHA256 recorded. Gzip CRC validates; selected float32 row bytes copied unchanged.','sourceChecksumExternallyVerified':not bool(a.original_sha256)},'selection':{'policy':'Priority union of exact-case original benchmark vocabulary and data/curated-vocabulary.json; then fill with earliest original model entries matching [A-Za-z][A-Za-z0-9_.\'-]{0,79}, excluding duplicates. Final subset retains original model order. No analogy outcomes enter selection. Original order is not asserted to be an exact frequency ranking.','benchmarkVocabularyPrioritized':True,'requestedPriorityCount':len(priority),'foundPriorityCount':len(found),'benchmarkWordsAvailable':len(benchmark_words&found.keys()),'benchmarkWordsTotal':len(benchmark_words),'missingPriorityWords':sorted(priority-set(found)),'curatedSha256':digest(ROOT/'data/curated-vocabulary.json')},'license':{'status':'Unverified redistribution rights','redistributionAllowed':False,'source':'https://raw.githubusercontent.com/RaRe-Technologies/gensim-data/master/list.json','evidence':'Gensim registry says license: not found. Word2Vec code Apache-2.0 license is not treated as a model license.','publicMode':'Do not bundle vectors, prepared .w2v or projections. Use explicit local Google News subset import.','localUse':'Local access remains available, subject to applicable rights. No license grant inferred.'},'benchmark':{'file':'benchmark.json','questions':benchmark['questionCount'],'eligible':sum(eligible.values()),'excluded':benchmark['questionCount']-sum(eligible.values()),'perCategoryEligible':eligible,'caseHandling':'Exact, case-sensitive','scoring':'unit(b)-unit(a)+unit(c), cosine ranking, exclude a/b/c; no original-program forced uppercase','candidateCount':SIZE},'text8':{'file':'text8.json','tokens':corpus['tokenCount'],'vocabularySize':corpus['vocabularySize'],'tokensSha256':corpus['tokensSha256'],'jsonSha256':digest(out/'text8.json')},'preparationSeconds':round(time.perf_counter()-started,3)}
    manifest['files']={p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(out.iterdir()) if p.is_file() and p.name!='manifest.json'}
    json_write(out/'manifest.json',manifest)
    print(json.dumps({'count':SIZE,'dimensions':DIM,'vectorsSha256':vsha,'eligible':sum(eligible.values()),'missingPriority':manifest['selection']['missingPriorityWords'],'seconds':manifest['preparationSeconds']},indent=2),flush=True)
if __name__=='__main__':main()
