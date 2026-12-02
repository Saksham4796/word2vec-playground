#!/usr/bin/env python3
"""Read-only, fail-closed audit of this project's public files, Git index/history.

Default: inspect the proposed source allowlist and every file in docs/.
Add --staged and --history immediately before pushing. No network or Git mutation.
This is a task-specific publication boundary, not a general malware/license scanner.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ROOT_FILES = {
    '.gitignore', 'README.md', 'LICENSE', 'package.json', 'package-lock.json',
    'requirements-data.txt', 'DATA_PROVENANCE.md', 'DATA_VERIFICATION.md',
    'THIRD_PARTY_NOTICES.md', 'MATHEMATICAL_VERIFICATION.md', 'TEST_REPORT.md',
    'DEPLOYMENT_AUDIT.md',
}
DOC_FILES = {
    'docs/.nojekyll', 'docs/index.html', 'docs/LICENSE',
    'docs/DATA_PROVENANCE.md', 'docs/THIRD_PARTY_NOTICES.md',
    'docs/assets/app.js', 'docs/assets/style.css', 'docs/assets/KATEX-LICENSE.txt',
    'docs/assets/data/manifest.json', 'docs/assets/data/benchmark.json',
    'docs/data/licenses/GFDL_1_2.txt',
    'docs/data/licenses/WORD2VEC_APACHE_2_LICENSE.txt',
}
DATA_FILES = {
    'data/README.md', 'data/curated-vocabulary.json',
    'data/licenses/GFDL_1_2.txt', 'data/licenses/WORD2VEC_APACHE_2_LICENSE.txt',
}
BROWSER_TESTS = {'tests/browser.mjs', 'tests/exploration-browser.mjs', 'tests/learning-browser.mjs', 'tests/public-live.mjs', 'tests/data-access-browser.mjs'}
FONT_RE = re.compile(r'docs/assets/fonts/KaTeX_[A-Za-z0-9-]+\.woff2\Z')
SOURCE_RE = re.compile(r'src/[A-Za-z0-9_-]+\.(?:js|css)\Z')
SCRIPT_RE = re.compile(r'scripts/[A-Za-z0-9_-]+\.(?:mjs|py)\Z')
UNIT_TEST_RE = re.compile(r'tests/[A-Za-z0-9_-]+\.test\.js\Z')
MAX_PUBLIC_FILE = 20_000_000
# Exact credential formats are detected without displaying the matching secret.
SECRET_PATTERNS = (
    re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    re.compile(rb'\bgh[pousr]_[A-Za-z0-9]{20,}\b'),
    re.compile(rb'\bgithub_pat_[A-Za-z0-9_]{30,}\b'),
    re.compile(rb'\bAKIA[A-Z0-9]{16}\b'),
    re.compile(rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b'),
    re.compile(rb'(?i)authorization\s*[:=]\s*[\x22\x27]?bearer\s+[A-Za-z0-9_.~+/-]{20,}'),
)
EMBEDDED_RE = re.compile(rb'<script\b[^>]*\bid\s*=\s*[\x22\x27](?:model-data|asset-text8|hero-data)[\x22\x27]', re.I)
BLOB_RE = re.compile(rb'[A-Za-z0-9+/]{8192,}={0,2}')


def allowed(name):
    return (name in ROOT_FILES or name in DOC_FILES or name in DATA_FILES
            or name in BROWSER_TESTS or name == 'tests/test_data.py'
            or bool(FONT_RE.fullmatch(name) or SOURCE_RE.fullmatch(name)
                    or SCRIPT_RE.fullmatch(name) or UNIT_TEST_RE.fullmatch(name)))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def local_fingerprints():
    """Do not copy source content into the report; inspect local data only in RAM."""
    forbidden_hashes = set()
    manifest_path = ROOT / 'data/prepared/manifest.json'
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        for name, item in m.get('files', {}).items():
            if name != 'benchmark.json':
                forbidden_hashes.add(item['sha256'])
        forbidden_hashes.update(filter(None, [m.get('vectorsSha256'), m.get('source', {}).get('sha256')]))
    token_fingerprints = []
    text8_path = ROOT / 'data/prepared/text8.json'
    if text8_path.exists():
        words = json.loads(text8_path.read_text()).get('tokens', [])
        # Sixteen-word windows reject substantial corpus excerpts while allowing
        # ordinary educational words and the brief published provenance quotation.
        for i in range(0, max(0, len(words)-15), 32):
            chunk = words[i:i+16]
            token_fingerprints.extend([
                ' '.join(chunk).encode(),
                ','.join(json.dumps(w) for w in chunk).encode(),
                ', '.join(json.dumps(w) for w in chunk).encode(),
            ])
    return forbidden_hashes, token_fingerprints


def inspect_json_data(name, obj, failures):
    """Benchmark questions are separately licensed; computed model outputs are not shipped."""
    if name == 'docs/assets/data/benchmark.json':
        if obj.get('questionCount') != 19544 or len(obj.get('categories', [])) != 14:
            failures.append((name, 'Original benchmark schema/count mismatch'))
        expected_fields = {'source', 'sourceCommit', 'sourceSha256', 'license', 'categories', 'questionCount', 'vocabularySize', 'convention'}
        if set(obj) != expected_fields:
            failures.append((name, 'Benchmark contains unexpected top-level fields'))
        lines = []
        for cat in obj.get('categories', []):
            if set(cat) != {'name', 'kind', 'questions'}:
                failures.append((name, 'Benchmark contains non-source fields'))
                break
            lines.append(': '+cat['name'])
            for question in cat['questions']:
                if not isinstance(question, list) or len(question) != 4 or not all(isinstance(w, str) for w in question):
                    failures.append((name, 'Malformed original benchmark question'))
                    return
                lines.append(' '.join(question))
        reconstructed = ('\n'.join(lines)+'\n').encode()
        if sha256(reconstructed) != '8c29b3332afc46f3fb8be04cb5297bf96f39aa7131272dff57869b4485b22a36':
            failures.append((name, 'Benchmark content differs from the pinned original Apache-licensed source'))
        return
    if name != 'docs/assets/data/manifest.json':
        return
    if obj.get('count') != 50000 or obj.get('dimensions') != 300:
        failures.append((name, 'Original model identity/count/dimensions missing'))
    if obj.get('license', {}).get('redistributionAllowed') is not False:
        failures.append((name, 'Public manifest does not explicitly deny model redistribution'))
    if obj.get('benchmark', {}).get('precomputedResults'):
        failures.append((name, 'Public manifest still advertises local-only computed benchmark results'))
    def visit(value, location='root'):
        if isinstance(value, dict):
            if value.get('format') == 'word2vec-benchmark-results-v1':
                failures.append((name, 'Precomputed model-derived benchmark payload found'))
            for key, child in value.items():
                if key in ('coordinates', 'components', 'mean', 'vectors', 'vocabulary', 'tokens') and isinstance(child, (list, dict)):
                    failures.append((name, f'Restricted data array/object at {location}.{key}'))
                if isinstance(child, list) and len(child) > 1000:
                    failures.append((name, f'Unexpected large data array at {location}.{key}'))
                visit(child, location+'.'+str(key))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, location+f'[{i}]')
    visit(obj)


def inspect(name, data, failures, forbidden_hashes, token_fingerprints, scope):
    display = f'{scope}:{name}'
    if not allowed(name):
        failures.append((display, 'Path is outside the explicit public source/docs allowlist'))
        return
    if len(data) >= MAX_PUBLIC_FILE:
        failures.append((display, 'File is not below the 20 MB public-asset boundary'))
    if sha256(data) in forbidden_hashes:
        failures.append((display, 'File matches a locally restricted generated/source dataset'))
    if FONT_RE.fullmatch(name):
        if not data.startswith(b'wOF2') or len(data) > 300000:
            failures.append((display, 'Unexpected font payload'))
        installed = ROOT/'node_modules/katex/dist/fonts'/pathlib.PurePosixPath(name).name
        if installed.exists() and installed.read_bytes() != data:
            failures.append((display, 'Font differs from the installed KaTeX distribution'))
        return
    try:
        text = data.decode('utf8')
    except UnicodeDecodeError:
        failures.append((display, 'Unexpected binary content outside the font allowlist'))
        return
    for pattern in SECRET_PATTERNS:
        if pattern.search(data):
            failures.append((display, 'Credential/private-key pattern found (value redacted)'))
            break
    if name.endswith('.html') and EMBEDDED_RE.search(data):
        failures.append((display, 'Populated offline/hero/corpus script element found'))
    if BLOB_RE.search(data):
        failures.append((display, 'Unexpected long encoded payload requires manual review'))
    if any(chunk in data for chunk in token_fingerprints):
        failures.append((display, 'Substantial fixed Text8 token sequence found'))
    if name.startswith('docs/assets/data/'):
        try:
            inspect_json_data(name, json.loads(text), failures)
        except (ValueError, TypeError, AttributeError):
            failures.append((display, 'Public data asset is invalid JSON/schema'))
    if name == 'docs/index.html':
        if not re.search(r'"mode"\s*:\s*"public"', text):
            failures.append((display, 'Entry point is not explicitly public mode'))
    return


def proposed_files():
    names = {n for n in ROOT_FILES|DOC_FILES|DATA_FILES|BROWSER_TESTS if (ROOT/n).exists()}
    for folder in ('docs', 'src', 'scripts'):
        if (ROOT/folder).exists():
            for path in (ROOT/folder).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    names.add(path.relative_to(ROOT).as_posix())
    for path in (ROOT/'tests').glob('*.test.js'):
        names.add(path.relative_to(ROOT).as_posix())
    if (ROOT/'tests/test_data.py').exists():
        names.add('tests/test_data.py')
    return sorted(names)


def git(*args):
    result = subprocess.run(['git', '-C', str(ROOT), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f'Git inspection failed: {args[0]} (exit {result.returncode}); no credentials or stderr emitted')
    return result.stdout


def inspect_git(mode, inspect_blob, failures):
    seen = set()
    if mode == 'staged':
        for entry in git('ls-files', '--stage', '-z').split(b'\0'):
            if not entry:
                continue
            header, filename = entry.split(b'\t', 1)
            filemode, oid, stage = header.decode().split()
            name = filename.decode('utf8')
            if filemode != '100644' and filemode != '100755':
                failures.append((f'index:{name}', 'Symlink/submodule/non-regular file disallowed'))
            if stage != '0':
                failures.append((f'index:{name}', 'Unresolved index stage'))
            inspect_blob(name, oid, 'index')
            seen.add((name, oid))
        if not seen:
            failures.append(('index', 'No files are staged/tracked; nothing concrete to audit'))
    else:
        commits = git('rev-list', '--all').decode().splitlines()
        if not commits:
            failures.append(('history', 'No commits exist; history audit is not yet complete'))
        for commit in commits:
            for entry in git('ls-tree', '-r', '-z', '--full-tree', commit).split(b'\0'):
                if not entry:
                    continue
                header, filename = entry.split(b'\t', 1)
                filemode, kind, oid = header.decode().split()
                name = filename.decode('utf8')
                if filemode not in ('100644', '100755') or kind != 'blob':
                    failures.append((f'history:{name}', 'Non-regular Git tree entry disallowed'))
                    continue
                if (name, oid) in seen:
                    continue
                seen.add((name, oid))
                inspect_blob(name, oid, 'history')
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', action='store_true', help='Also audit every actual Git index blob')
    parser.add_argument('--history', action='store_true', help='Also audit every reachable commit/tree blob')
    parser.add_argument('--report', type=pathlib.Path, help='Optional local-only JSON output under .local/')
    args = parser.parse_args()
    failures=[]; inventories={}; forbidden_hashes, token_fingerprints=local_fingerprints()
    files = proposed_files()
    for name in files:
        path=ROOT/name
        if path.is_symlink():
            failures.append((name,'Public candidate is a symlink'))
            continue
        data=path.read_bytes()
        inspect(name,data,failures,forbidden_hashes,token_fingerprints,'working')
        inventories[name]={'bytes':len(data),'sha256':sha256(data)}
    required=DOC_FILES
    for name in sorted(required):
        if not (ROOT/name).is_file():
            failures.append((name,'Required public artifact is missing'))
    checked={}
    def inspect_blob(name,oid,scope):
        if not allowed(name):
            failures.append((f'{scope}:{name}','Path is outside the explicit public source/docs allowlist'))
            return
        size=int(git('cat-file','-s',oid))
        if size>=MAX_PUBLIC_FILE:
            failures.append((f'{scope}:{name}','Oversized Git blob disallowed'))
            return
        inspect(name,git('cat-file','blob',oid),failures,forbidden_hashes,token_fingerprints,scope)
    for mode,enabled in (('staged',args.staged),('history',args.history)):
        if enabled:
            try:checked[mode]=inspect_git(mode,inspect_blob,failures)
            except (RuntimeError,UnicodeError,ValueError) as e:failures.append((mode,str(e)))
    result={'passed':not failures,'workingFiles':len(files),'publicDocsBytes':sum(v['bytes'] for k,v in inventories.items() if k.startswith('docs/')),'gitChecks':checked,'localSourceFingerprintsAvailable':bool(forbidden_hashes and token_fingerprints),'checks':['explicit path allowlist','no raw/prepared/offline/image/report artifacts','no exact restricted payload hashes','no long embedded encoded payload','no populated offline HTML script elements','no substantial fixed-corpus sequences','no credential/private-key patterns','public manifest schema and distribution boundary','font identity where installed dependency exists'],'failures':[{'path':p,'reason':r} for p,r in failures],'files':inventories}
    if args.report:
        output=args.report.resolve()
        if (ROOT/'.local').resolve() not in output.parents:
            raise SystemExit('Audit JSON reports may only be written under project .local/')
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
    return 0 if not failures else 1

if __name__=='__main__':
    sys.exit(main())
