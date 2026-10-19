"""Fetch pinned external sources. Never overwrite an existing modified checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCES = (
    ('data/lasa/raw', 'https://github.com/epfl-lasa/LASAHandwritingDataset.git',
     '38304f7c0ac4708b0fd38331d94d02095ad0ccfd'),
    ('thirdparty/lpvds', 'https://github.com/penn-figueroa-lab/lpvds.git',
     '442c37157fc2a2c7b66c082feffb007788c7a1e3'),
    ('thirdparty/lpvds/src/damm', 'https://github.com/sunan-sun/damm.git',
     '84894825b06292f8c480165bb47812707d130e7e'),
    ('thirdparty/lpvds/src/dsopt', 'https://github.com/sunan-sun/dsopt.git',
     '8ae915e663896b87da82997d7d20845f9bf84232'),
)


def revision(path):
    if not (path/'.git').exists():
        raise ValueError(f'Not a standalone Git checkout: {path}')
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def check_sources(include_lpvds=True):
    for relative, _, commit in SOURCES[:None if include_lpvds else 1]:
        path = ROOT/relative
        if revision(path) != commit:
            raise ValueError(f'Unexpected source revision: {path}; expected {commit}')
    hashes = json.loads((HERE/'source_hashes.json').read_text())
    for relative, expected in hashes.items():
        if not include_lpvds and relative.startswith('thirdparty/'):
            continue
        path = ROOT/relative
        content = path.read_bytes()
        if path.suffix == '.py':
            content = content.replace(b'\r\n', b'\n').rstrip(b'\n')+b'\n'
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Source/data differs from tested version: {path}')


def prepare():
    for relative, url, commit in SOURCES:
        path = ROOT/relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['git', 'clone', url, str(path)], check=True)
            subprocess.run(['git', '-C', str(path), 'checkout', '--detach', commit], check=True)
        elif revision(path) != commit:
            raise ValueError(f'Existing checkout has another revision; not changing {path}')
    command = ['git', '-C', str(ROOT/'thirdparty/lpvds'), 'apply', '--unidiff-zero',
               '--ignore-space-change']
    patch = str(HERE/'lpvds.patch')
    applied = subprocess.run(command+['--reverse', '--check', patch], capture_output=True)
    if applied.returncode != 0:
        subprocess.run(command+['--check', patch], check=True)
        subprocess.run(command+[patch], check=True)
    check_sources()
    print('Pinned LASA and LPV-DS sources verified. Main DSP environment was not modified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify only; no network or edits')
    args = parser.parse_args()
    check_sources() if args.check else prepare()
