# PulmoAI et NIH ChestX-ray14

[Liste des 5 500 images, liens directs et empreintes SHA-256](NIH-5500.csv)

Pour lancer rapidement la version à trois classes, extraire [ressources.zip](https://github.com/nachitzaid/PulmoAI/releases/download/donnees-v1/ressources.zip), [5500.zip](https://github.com/nachitzaid/PulmoAI/releases/download/donnees-v1/5500.zip) et [5500_long.zip](https://github.com/nachitzaid/PulmoAI/releases/download/donnees-v1/5500_long.zip) à la racine du projet. Les images nécessaires à la galerie sont disponibles via le script download_nih.py indiqué dans le README.

Le [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) fournit les données. Les 5 500 radiographies anonymisées constituent le sous-ensemble utilisé par PulmoAI. Les annotations sont issues du jeu NIH. Utilisation pédagogique uniquement.

Wang X., Peng Y., Lu L., Lu Z., Bagheri M., Summers R. (2017). ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. IEEE CVPR, 3462–3471. [Article](https://doi.org/10.1109/CVPR.2017.369).

[Conditions et attribution](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest).

Les archives ZIP sont indépendantes. Extraire leur contenu à la racine du projet. Les archives numerotées NIH contiennent les images. Les archives des expériences incluent les poids, résultats, seuils et répartitions. Les annotations et les exemples sont dans ressources.zip.
