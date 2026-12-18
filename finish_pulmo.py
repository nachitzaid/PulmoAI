"""Attendre le téléchargement actif puis vérifier, entraîner et exécuter le notebook."""
import time
import sys
import subprocess
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from train_pulmo import ROOT, DATA, cohort


def notebook(n):
    doc = nbformat.read(ROOT/'PulmoAI.ipynb',as_version=4)
    NotebookClient(doc,timeout=240,kernel_name='python3').execute(cwd=str(ROOT))
    nbformat.write(doc,ROOT/'experiments'/str(n)/'PulmoAI_execute.ipynb')


if __name__ == '__main__':
    if '--pilot' in sys.argv:
        notebook(1500)
    else:
        names = set(cohort(5500).index)
        folder = DATA/'images'
        last = -1
        while True:
            count = len(names.intersection(p.name for p in folder.glob('*.png')))
            if count != last:
                print(count, 'images disponibles',flush=True)
                last,changed = count,time.monotonic()
            if count == len(names) or time.monotonic()-changed>900:
                break
            time.sleep(30)
        subprocess.run([sys.executable,'download_nih.py','--limit','5500','--workers','2'],cwd=ROOT,check=True)
        if not (ROOT/'experiments/5500/ready.json').exists():
            subprocess.run([sys.executable,'-u','train_pulmo.py'],cwd=ROOT,check=True)
        notebook(5500)
