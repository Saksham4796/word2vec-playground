#!/usr/bin/env python3
"""Prepare the exact original datasets on this computer; never upload any data.

Run from a downloaded/cloned project: python3 scripts/prepare_local.py
Creates .venv-data inside this project, installs pinned NumPy, and runs the
existing checksum-verified acquisition and deterministic preparation scripts.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def run(command):
    print('Running:', ' '.join(str(arg) for arg in command), flush=True)
    subprocess.run([str(arg) for arg in command], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Exact original GoogleNews-vectors-negative300.bin.gz already downloaded locally (the published Gensim-mirror checksum must match).')
    args = parser.parse_args()
    if sys.version_info < (3, 9) or sys.version_info >= (3, 13):
        parser.error('Use Python 3.9–3.12 for the pinned NumPy 2.0.2 dependency; for example, python3.12 scripts/prepare_local.py.')
    env = ROOT / '.venv-data'
    python = env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    if not python.exists():
        print('Creating the project-local Python environment:', env, flush=True)
        venv.EnvBuilder(with_pip=True).create(env)
    run([python, '-m', 'pip', 'install', '-r', ROOT / 'requirements-data.txt'])
    acquire = [python, ROOT / 'scripts/download_data.py']
    if args.model:
        acquire += ['--model', args.model.expanduser().resolve()]
    run(acquire)
    run([python, ROOT / 'scripts/prepare_benchmark.py'])
    run([python, ROOT / 'scripts/prepare_text8.py'])
    prepare = [python, ROOT / 'scripts/prepare_embeddings.py']
    if args.model:
        prepare += ['--model', args.model.expanduser().resolve()]
    run(prepare)
    print('\nPreparation complete. These files remain on your computer:')
    print('  Original embeddings:', ROOT / 'data/prepared/google-news.w2v')
    print('  Fixed Text8 subset:', ROOT / 'data/prepared/text8.json')
    print('Open those exact files in the public playground. No server or upload is needed.')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f'Preparation stopped because a required command failed (exit {error.returncode}). No alternative vectors were substituted.', file=sys.stderr)
        raise SystemExit(error.returncode)
