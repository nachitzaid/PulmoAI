# PulmoAI

Application universitaire de classification multi-étiquette de radiographies thoraciques. Les scores sont expérimentaux et ne constituent pas un diagnostic.

## Ouvrir le projet

Pour retrouver la version à trois classes, télécharger les [archives publiques](https://github.com/nachitzaid/PulmoAI/releases/tag/donnees-v1) depuis la racine du dépôt cloné avec Python 3.10 ou supérieur.

```console
python restaurer.py
```

Le script vérifie les empreintes SHA-256 et conserve les ZIP dans `.work/telechargements` pour la reprise. Prévoir 5 Go libres. Si un lot est temporairement indisponible, relancer la commande ultérieurement. Une fois ressources.zip extrait, on peut aussi récupérer les 5 500 PNG directement depuis le miroir NIH avec `python download_nih.py --limit 5500 --seed 42` après installation de Pillow.

Les données proviennent du [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC). Voir [la référence scientifique et le contenu des archives](DONNEES.md).

Dans VS Code, ouvrir [PulmoAI.code-workspace](PulmoAI.code-workspace). Pour lancer l’application sous Windows, double-cliquer sur [run_app.bat](run_app.bat).

## Retrouver les fichiers

| Emplacement | Contenu |
|---|---|
| [PulmoAI.ipynb](PulmoAI.ipynb) | Notebook principal à ouvrir avec le noyau Python de .venv-app |
| [cxr_app](cxr_app/) | Interface Streamlit, Grad-CAM, exemples et modèle d’origine |
| [data/NIH](data/NIH/) | Métadonnées et images locales |
| [experiments/1500](experiments/1500/) | Modèles et notebook exécuté du pilote |
| [experiments/5500](experiments/5500/) | Expérience complète, fichiers créés progressivement |
| [archives](archives/) | Notebook d’origine, diaporama, générateurs, documentation et illustrations |

## Entraînement et vérification

Depuis la racine du projet, utiliser PowerShell et Python 3.12. Installer les dépendances de recherche si nécessaire.

```powershell
.\.venv-app\Scripts\python.exe -m pip install -r requirements-training.txt
```

- `download_nih.py --limit 5500 --workers 2` récupère les images du tirage depuis le CSV local.
- `train_pulmo.py` entraîne les trois modèles. Il exige un dossier de sortie neuf.
- `finish_pulmo.py` attend les images, les vérifie, lance l’entraînement et exécute le notebook. Ne pas lancer de deuxième instance pendant un entraînement.
- `check_pulmo.py` teste l’interface avec un journal temporaire.

L’application charge en priorité l’expérience 5500 si son fichier ready.json existe, puis le pilote 1500, puis le modèle d’origine. Le notebook exécuté est enregistré sous PulmoAI_execute.ipynb dans le dossier de l’expérience.

Exécuter les anciens générateurs uniquement depuis archives pour isoler leurs sorties.
