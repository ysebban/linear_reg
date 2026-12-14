# Estimer le prix d’une voiture à partir de son kilométrage

Ce projet de 42 ajuste une droite sur 24 annonces par descente de gradient. Le programme ramène les kilométrages à une échelle plus petite pendant l’entraînement, puis reconvertit la pente en prix par kilomètre.

En retirant chaque voiture à tour de rôle, l’erreur absolue moyenne est de **604,58**, contre **1 080,81** en utilisant le prix moyen des autres voitures. [Détail des erreurs](REPORT.md)

## Essayer le modèle

Python 3.9 ou plus récent suffit pour ces commandes.

~~~sh
python3 trainer.py
python3 guesser.py
~~~

Saisir un kilométrage puis quitter avec q. L’entraînement écrit les coefficients et l’historique du coût dans theta.json. Avant le premier entraînement, les deux coefficients valent zéro par convention. Un fichier invalide provoque une erreur.

## Vérifier les résultats

~~~sh
python3 -m unittest -v
python3 benchmark.py
~~~

Pour afficher la droite ajustée et comparer ses coefficients à la solution analytique, installer matplotlib puis lancer [checker.py](checker.py) après l’entraînement.

[Entraînement](trainer.py) · [Prédiction](guesser.py) · [Évaluation](benchmark.py)
