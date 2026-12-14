"""Mesure les erreurs en retirant successivement chaque voiture."""
from statistics import mean, median

from trainer import load_csv, train_model


def evaluate(cars):
    errors, baseline = [], []
    for i, car in enumerate(cars):
        train = cars[:i] + cars[i + 1:]
        intercept, slope, _ = train_model(train)
        prediction = intercept + slope * car["mileage"]
        errors.append(abs(car["price"] - prediction))
        baseline.append(abs(car["price"] - mean(row["price"] for row in train)))
    return mean(errors), mean(baseline), median(errors), max(errors), cars[errors.index(max(errors))]["mileage"]


if __name__ == "__main__":
    cars = load_csv("data.csv")
    model, baseline, typical, worst, mileage = evaluate(cars)
    print(f"{len(cars)} voitures | erreur moyenne {model:.2f} | prix moyen {baseline:.2f}")
    print(f"Médiane {typical:.2f} | maximum {worst:.2f} à {mileage} km")
