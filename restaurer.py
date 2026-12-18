"""Restaure les archives publiées sans remplacer de fichiers locaux différents."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
BASE = 'https://github.com/nachitzaid/PulmoAI/releases/download/donnees-v1/'


def restore(path, digest, root):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Archive invalide {path}')
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist(), key=lambda s: s.endswith('/ready.json')):
            dest = (root/name).resolve()
            if not dest.is_relative_to(root):
                raise ValueError(name)
            data = archive.read(name)
            if dest.exists():
                if dest.read_bytes() != data:
                    raise FileExistsError(f'Fichier local différent {dest}')
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as output:
                output.write(data)


if __name__ == '__main__':
    cache = ROOT/'.work'/'telechargements'
    cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT/'archives-nih.json').read_text())
    for i, (name, digest) in enumerate(manifest.items(), 1):
        print(f'{i}/{len(manifest)} {name}', flush=True)
        path = cache/name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            with urllib.request.urlopen(BASE+name, timeout=180) as src, path.open('wb') as dst:
                shutil.copyfileobj(src, dst)
        restore(path, digest, ROOT)
    print('Archives vérifiées et restaurées.')
