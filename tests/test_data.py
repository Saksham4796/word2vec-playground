"""Full real-dataset tests. Run python3 -m unittest discover -s tests -p 'test_data.py'."""
import hashlib,json,pathlib,struct,sys,unittest
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];P=ROOT/'data/prepared';sys.path.insert(0,str(ROOT/'scripts'))
from prepare_benchmark import parse_benchmark

class PreparedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads((P/'manifest.json').read_text());cls.vocab=json.loads((P/'vocab.json').read_text());cls.raw=b''.join((P/c['file']).read_bytes() for c in cls.manifest['chunks']);cls.x=np.frombuffer(cls.raw,dtype='<f4').reshape(50000,300);cls.pca=json.loads((P/'projection.json').read_text())
    def test_exact_shape_precision_and_vocabulary(self):
        self.assertEqual(len(self.vocab),50000);self.assertEqual(len(set(self.vocab)),50000);self.assertEqual(self.x.dtype,np.dtype('<f4'));self.assertEqual(self.x.shape,(50000,300));self.assertEqual(self.x.nbytes,60000000);self.assertTrue(np.isfinite(self.x).all());self.assertIn('New_York',self.vocab);self.assertIn('Apple',self.vocab);self.assertIn('apple',self.vocab)
    def test_chunk_integrity(self):
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(),self.manifest['vectorsSha256'])
        for c in self.manifest['chunks']:
            raw=(P/c['file']).read_bytes();self.assertLess(len(raw),20000000);self.assertEqual(len(raw),c['bytes']);self.assertEqual(hashlib.sha256(raw).hexdigest(),c['sha256'])
    def test_every_original_row_hash(self):
        reference=json.loads((P/'preservation.json').read_text());self.assertEqual(len(reference['originalRowSha256']),50000)
        for i,h in enumerate(reference['originalRowSha256']):self.assertEqual(hashlib.sha256(self.raw[i*1200:(i+1)*1200]).hexdigest(),h)
        independent=json.loads((P/'original-verification.json').read_text());self.assertTrue(independent['passed']);self.assertEqual(independent['vectorsSha256'],self.manifest['vectorsSha256']);self.assertEqual(independent['checkedCoordinates'],15000000)
    def test_pca_orthonormal_and_actual_projection(self):
        basis=np.asarray(self.pca['components']);mean=np.asarray(self.pca['mean']);coords=np.asarray(self.pca['coordinates']);np.testing.assert_allclose(basis@basis.T,np.eye(3),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(mean,self.x.astype('f8').mean(0),rtol=1e-12,atol=1e-12)
        samples=[0,1,20,999,12000,49999];np.testing.assert_allclose((self.x[samples].astype('f8')-mean)@basis.T,coords[samples],rtol=1e-12,atol=1e-12)
        self.assertTrue(0<sum(self.pca['explainedVariance'])<1)
    def test_import_container_matches_chunks(self):
        b=(P/'google-news.w2v').read_bytes();n=struct.unpack('<I',b[:4])[0];h=json.loads(b[4:4+n]);self.assertEqual(h['format'],'word2vec-playground-v1');self.assertEqual(h['sourceModel'],'GoogleNews-vectors-negative300');self.assertEqual(h['vocabulary'],self.vocab);self.assertEqual(h['count'],50000);self.assertEqual(h['dimensions'],300);self.assertEqual(h['vectorsSha256'],self.manifest['vectorsSha256']);self.assertEqual(b[n+4:],self.raw)
    def test_fixed_corpus_and_frequency(self):
        import collections
        corpus=json.loads((P/'text8.json').read_text());self.assertEqual(len(corpus['tokens']),20000);self.assertEqual(len(set(corpus['tokens'])),4290);self.assertEqual(dict(collections.Counter(corpus['tokens'])),corpus['counts']);self.assertEqual(hashlib.sha256(' '.join(corpus['tokens']).encode()).hexdigest(),corpus['tokensSha256']);self.assertEqual(corpus['tokens'][:4],['anarchism','originated','as','a'])
    def test_benchmark_preservation_and_coverage(self):
        b=json.loads((P/'benchmark.json').read_text());self.assertEqual(b['categories'],parse_benchmark((ROOT/'data/raw/questions-words.txt').read_text()));self.assertEqual(sum(len(c['questions']) for c in b['categories']),19544);v=set(self.vocab);self.assertTrue(all(w in v for c in b['categories'] for q in c['questions'] for w in q));self.assertEqual(b['vocabularySize'],905)
    def test_reference_results_match_scalar_independent_cosine(self):
        import math
        f=json.loads((P/'reference-results.json').read_text());ids={w:i for i,w in enumerate(self.vocab)}
        for row in f['similarities']:
            a=list(map(float,self.x[ids[row['a']]]));b=list(map(float,self.x[ids[row['b']]]));cos=sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b));self.assertAlmostEqual(cos,row['cosine'],places=12)
    def test_benchmark_summary_is_derived_from_results(self):
        b=json.loads((P/'benchmark-results.json').read_text());self.assertEqual(b['vectorsSha256'],self.manifest['vectorsSha256']);n=c1=c5=0
        for c in b['categories']:
            for r in c['results']:
                if not r['eligible']:continue
                n+=1; top=[w['word'] for w in r['top']];self.assertTrue(set(top).isdisjoint(r['question'][:3]));self.assertEqual(len(top),5);self.assertEqual(r['top1'],top[0]==r['question'][3]);self.assertEqual(r['top5'],r['question'][3] in top);c1+=r['top1'];c5+=r['top5']
        self.assertEqual(n,b['summary']['eligible']);self.assertEqual(c1,b['summary']['correct1']);self.assertEqual(c5,b['summary']['correct5']);self.assertAlmostEqual(c1/n,b['summary']['top1'])
    def test_source_checksum_and_policy_are_recorded(self):
        m=self.manifest;self.assertEqual(m['source']['md5'],'a5e5354d40acb95f9ec66d5977d140ef');self.assertEqual(m['source']['bytes'],1743563840);self.assertTrue(m['source']['sourceChecksumExternallyVerified']);self.assertFalse(m['license']['redistributionAllowed']);self.assertTrue(m['selection']['benchmarkVocabularyPrioritized'])
if __name__=='__main__':unittest.main()
