import json
import math
import sys

JSON_PATH = "theta.json"


def load_theta(path: str = JSON_PATH) -> tuple[float, float]:
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    intercept, slope = float(data["theta0"]), float(data["theta1"])
    if not math.isfinite(intercept) or not math.isfinite(slope):
        raise ValueError("Coefficients non finis")
    return intercept, slope


def main() -> int:
    try:
        intercept, slope = load_theta()
    except FileNotFoundError:
        print("Modèle absent. Lancez python3 trainer.py pour entraîner le modèle.")
        print("Avant entraînement, les deux coefficients sont initialisés à zéro.")
        intercept, slope = 0.0, 0.0
        label = "Valeur initiale avant entraînement"
    except (ValueError, KeyError, TypeError, OverflowError, OSError):
        print("theta.json illisible ou invalide. Relancez python3 trainer.py.",
              file=sys.stderr)
        return 1
    else:
        label = "Prix estimé"

    while True:
        try:
            response = input("Kilométrage (q pour quitter) : ").strip()
        except (KeyboardInterrupt, EOFError):
            return 0
        if response.lower() in {"exit", "q"}:
            return 0
        try:
            mileage = float(response)
        except ValueError:
            print("Entrez un nombre.")
            continue
        if not math.isfinite(mileage) or mileage < 0:
            print("Le kilométrage doit être fini et positif ou nul.")
            continue
        price = intercept + slope * mileage
        if price < 0 or not math.isfinite(price):
            print("Le modèle ne donne pas de prix plausible pour ce kilométrage.")
            continue
        print(f"{label} : {price:.2f}")


if __name__ == "__main__":
    sys.exit(main())
