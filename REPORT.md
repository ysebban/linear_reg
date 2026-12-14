# Validation sur 24 voitures

Pour chaque annonce, le programme retire la voiture, ajuste une droite sur les 23 restantes et prédit le prix de celle qui manque. L’échelle des kilomètres et le prix moyen de référence sont recalculés à chaque tour.

| Méthode | Erreur absolue moyenne |
|---|---:|
| Prix moyen des 23 autres voitures | 1 080,81 |
| Régression linéaire | 604,58 |

Pour la droite, l’erreur absolue médiane est de 562,84. La plus grande erreur atteint 1 819,64 pour la voiture de 139 800 km. Les valeurs sont exprimées dans l’unité de prix du CSV.

La commande `python3 benchmark.py` utilise 100 000 itérations par ajustement et un taux d’apprentissage de 0,001. Les 24 annonces ne renseignent ni la marque, ni l’âge, ni l’état des voitures. Une extrapolation au-delà des kilométrages observés peut donner un prix négatif.
