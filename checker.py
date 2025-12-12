import json
import trainer
import math
import matplotlib.pyplot as plt

def show_data_and_model(cars: list[dict], theta0: float, theta1: float, title: str = "Model"):
    xs = [car["mileage"] for car in cars]
    ys = [car["price"] for car in cars]

    plt.figure()
    # Data points
    plt.scatter(xs, ys, label="Data")

    # Regression line (just between min and max mileage)
    x_min = min(xs)
    x_max = max(xs)
    x_line = [x_min, x_max]
    y_line = [theta0 + theta1 * x_min, theta0 + theta1 * x_max]

    plt.plot(x_line, y_line, label="Model line")

    plt.xlabel("Mileage")
    plt.ylabel("Price")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def compute_metrics(cars: list[dict], theta0: float, theta1: float) -> dict:
    errors = []
    for car in cars:
        x = car["mileage"]
        y = car["price"]
        predict_price = theta0 + theta1 * x
        errors.append(predict_price - y)

    m = len(errors)
    if m == 0:
        raise ValueError("No data for metrics")

    sum_error = sum(errors)
    sse = sum(e * e for e in errors)      # Sum of Squared Errors
    mae = sum(abs(e) for e in errors) / m
    rmse = math.sqrt(sse / m)
    max_err = max(abs(e) for e in errors)

    return {
        "sum_error": sum_error,
        "sse": sse,
        "mae": mae,
        "rmse": rmse,
        "max_err": max_err,
    }

def find_raw_theta(cars:list[dict]) -> tuple[float, float] :
    #theta 0 =
    #theta 1 = 

    all_x = [car["mileage"] for car in cars]
    all_y = [car["price"] for car in cars]
    m = len(all_x)
    if m == 0:
        raise ValueError("No data in CSV")
    
    mean_x = sum(all_x) / m
    mean_y = sum(all_y) / m
    
    num = 0.0  # numerator for theta1
    den = 0.0  # denominator for theta1
    for x, y in zip(all_x, all_y):
        dx = x - mean_x
        dy = y - mean_y
        num += dx * dy
        den += dx * dx

    theta1 = num / den
    theta0 = mean_y - theta1 * mean_x
    return theta0, theta1


def main() -> None :
    #Open csv and load cars
    try: 
        with open(trainer.MODEL_PATH, "r", encoding="utf8") as f : 
            data = json.load(f)
            data_path = str(data["data_path"])
    except FileNotFoundError :
        print (".csv File not found. \n")
    cars = trainer.load_csv(data_path)
    
    #Show cloudDots (all cars on a simple graph)

    #Find T0 , T1 ,
    gradient_theta0, gradient_theta1 = trainer.train_model(cars)
    raw_theta0 , raw_theta1 = find_raw_theta(cars)
    print(f"Base theta0 = {raw_theta0}        Base theta1 = {raw_theta1}")
    print(f"Model theta0 = {gradient_theta0}         Model theta1 = {gradient_theta1}")
    print(f"Diff for theta0 {raw_theta0 - gradient_theta0:.10f}      Diff for theta1 {raw_theta1 - gradient_theta1:.10f}\n")

    #Find ErrorSum
    gradient_metrics = compute_metrics(cars, gradient_theta0, gradient_theta1)
    raw_metrics = compute_metrics(cars, raw_theta0, raw_theta1)
    
    print("\nGradient model metrics:")
    for k, v in gradient_metrics.items():
        print(f"  {k}: {v:.3f}")
    show_data_and_model(cars, gradient_theta0, gradient_theta1, "Gradient Model")
    print("\n Raw model metrics:")
    for k, v in raw_metrics.items():
        print(f"  {k}: {v:.3f}")
    show_data_and_model(cars, raw_theta0, raw_theta1, "Raw Model")
    #Show diff with Error sum

if __name__ == "__main__" : 
    main()
