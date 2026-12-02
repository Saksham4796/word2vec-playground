#!/usr/bin/env python3
"""Acquire original Word2Vec sources locally; never download alternative embeddings."""
from __future__ import annotations
import argparse, hashlib, json, pathlib, urllib.request, shutil, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
MODEL_URL = 'https://github.com/RaRe-Technologies/gensim-data/releases/download/word2vec-google-news-300/word2vec-google-news-300.gz'
MODEL_MD5 = 'a5e5354d40acb95f9ec66d5977d140ef'
MODEL_SIZE = 1743563840
WORD2VEC_COMMIT = '20c129af10659f7c50e86e3be406df663beff438'
BENCHMARK_URL = f'https://raw.githubusercontent.com/tmikolov/word2vec/{WORD2VEC_COMMIT}/questions-words.txt'
TEXT8_URL = 'https://mattmahoney.net/dc/text8.zip'
BENCHMARK_SHA256 = '8c29b3332afc46f3fb8be04cb5297bf96f39aa7131272dff57869b4485b22a36'

def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()

def download(url, path):
    path = pathlib.Path(path)
    if path.exists():
        print(f'Using existing {path}', flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    print(f'Downloading {url}', flush=True)
    req = urllib.request.Request(url, headers={'User-Agent':'Word2Vec-Playground-data-preparation/1.0'})
    with urllib.request.urlopen(req, timeout=90) as response, open(tmp, 'wb') as out:
        shutil.copyfileobj(response, out, length=1024*1024)
    tmp.rename(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skip-model', action='store_true', help='Prepare only corpus and benchmark sources')
    p.add_argument('--model', type=pathlib.Path, help='Use the exact locally obtained original Google News .bin.gz')
    a=p.parse_args(); RAW.mkdir(parents=True,exist_ok=True)
    download(TEXT8_URL, RAW/'text8.zip')
    download(BENCHMARK_URL, RAW/'questions-words.txt')
    if digest(RAW/'questions-words.txt') != BENCHMARK_SHA256: raise SystemExit('Pinned original analogy benchmark checksum mismatch')
    download(f'https://raw.githubusercontent.com/tmikolov/word2vec/{WORD2VEC_COMMIT}/LICENSE',RAW/'WORD2VEC_LICENSE')
    if not a.skip_model:
        model=a.model or RAW/'GoogleNews-vectors-negative300.bin.gz'
        if not a.model: download(MODEL_URL,model)
        if model.stat().st_size != MODEL_SIZE or digest(model,'md5') != MODEL_MD5:
            raise SystemExit('Model does not match the documented Gensim mirror. Do not continue; see DATA_PROVENANCE.md for the local original-file route.')
        print('Original model mirror integrity verified (published size and MD5). SHA-256:',digest(model))
    print('Sources ready. Run prepare_text8.py, prepare_benchmark.py, then prepare_embeddings.py.')
if __name__=='__main__': main()
