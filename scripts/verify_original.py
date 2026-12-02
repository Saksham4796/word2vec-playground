#!/usr/bin/env python3
"""Independently rescan original binary and compare every selected vector byte."""
import argparse,gzip,hashlib,json,pathlib,struct,time
from download_data import ROOT,RAW,digest

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',type=pathlib.Path,default=RAW/'GoogleNews-vectors-negative300.bin.gz');args=parser.parse_args()
    start=time.perf_counter();p=ROOT/'data/prepared'; m=json.loads((p/'manifest.json').read_text()); vocab=json.loads((p/'vocab.json').read_text()); ids={w:i for i,w in enumerate(vocab)}
    packed=b''.join((p/c['file']).read_bytes() for c in m['chunks']);checked=set()
    # Independent parser: read 64KiB buffers and locate space delimiters; fixed-width vectors.
    assert digest(args.model)==m['source']['sha256'], 'Source file differs from extraction source'
    opener=gzip.open if str(args.model).endswith('.gz') else open
    with opener(args.model,'rb') as f:
        assert f.readline()==b'3000000 300\n'
        buf=b'';offset=0
        for source_index in range(3000000):
            while True:
                while offset<len(buf) and buf[offset] in (10,13):offset+=1
                space=buf.find(b' ',offset)
                if space>=0 and len(buf)>=space+1+1200:break
                more=f.read(1024*1024)
                if not more:raise AssertionError('Unexpected EOF')
                buf=buf[offset:]+more;offset=0
            wb=buf[offset:space]; raw=buf[space+1:space+1201]; offset=space+1201
            try:w=wb.decode('utf8')
            except UnicodeDecodeError:continue
            if w in ids:
                i=ids[w];assert raw==packed[i*1200:(i+1)*1200],f'Byte mismatch {w}';checked.add(w)
        assert not (buf[offset:]+f.read()).strip(), 'Unexpected trailing non-whitespace bytes'
        assert len(checked)==50000
    out={'passed':True,'checkedVectors':len(checked),'checkedCoordinates':len(checked)*300,'comparison':'byte-for-byte (all 1,200 bytes of every selected original row)','sourceSha256':m['source']['sha256'],'vectorsSha256':hashlib.sha256(packed).hexdigest(),'seconds':round(time.perf_counter()-start,3)}
    result=p/'original-verification.json';result.write_text(json.dumps(out,indent=2));m['files'][result.name]={'bytes':result.stat().st_size,'sha256':digest(result)};(p/'manifest.json').write_text(json.dumps(m,separators=(',',':')));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
