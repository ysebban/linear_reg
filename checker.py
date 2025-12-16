# import json
# import math
# import matplotlib.pyplot as plt
# import trainer


# MODEL_PATH = trainer.MODEL_PATH


# # ---------- Loading helpers ----------

# def load_model(path: str = MODEL_PATH) -> tuple[float, float, list[float], str]:
#     """
#     Load theta0, theta1, cost_history and data_path from the JSON model file.
#     """
#     with open(path, "r", encoding="utf8") as f:
#         data = json.load(f)

#     theta0 = float(data["theta0"])
#     theta1 = float(data["theta1"])
#     cost_history = data.get("cost_history", [])
#     data_path = data.get("data_path", "data.csv")

#     return theta0, theta1, cost_history, data_path


# def find_raw_theta(cars: list[dict]) -> tuple[float, float]:
#     """
#     Closed-form solution for simple linear regression:
#         theta1 = Σ(x - mean_x)*(y - mean_y) / Σ(x - mean_x)^2
#         theta0 = mean_y - theta1 * mean_x
#     """
#     if not cars:
#         raise ValueError("No data in CSV")

#     xs = [car["mileage"] for car in cars]
#     ys = [car["price"] for car in cars]
#     m = len(xs)

#     mean_x = sum(xs) / m
#     mean_y = sum(ys) / m

#     num = 0.0
#     den = 0.0
#     for x, y in zip(xs, ys):
#         dx = x - mean_x
#         dy = y - mean_y
#         num += dx * dy
#         den += dx * dx

#     theta1 = num / den
#     theta0 = mean_y - theta1 * mean_x
#     return theta0, theta1


# # ---------- Metrics ----------

# def compute_metrics(cars: list[dict], theta0: float, theta1: float) -> dict:
#     """
#     Compute error metrics for a given (theta0, theta1) on the dataset.
#     """
#     if not cars:
#         raise ValueError("No data for metrics")

#     errors = []
#     ys = []

#     for car in cars:
#         x = float(car["mileage"])
#         y = float(car["price"])
#         y_hat = theta0 + theta1 * x
#         errors.append(y_hat - y)
#         ys.append(y)

#     m = len(errors)
#     sum_error = sum(errors)
#     sse = sum(e * e for e in errors)           # Sum of Squared Errors
#     mae = sum(abs(e) for e in errors) / m      # Mean Absolute Error
#     rmse = math.sqrt(sse / m)                  # Root Mean Squared Error
#     max_error = max(abs(e) for e in errors)
#     max_sq_error = max(e * e for e in errors)

#     mean_y = sum(ys) / m
#     sst = sum((y - mean_y) ** 2 for y in ys)   # Total Sum of Squares
#     r2 = 1.0 - (sse / sst) if sst != 0 else 0.0

#     return {
#         "sum_error": sum_error,
#         "sse": sse,
#         "mae": mae,
#         "rmse": rmse,
#         "max_error": max_error,
#         "max_sq_error": max_sq_error,
#         "r2": r2,
#     }


# def print_summary(
#     cars: list[dict],
#     gd_theta0: float,
#     gd_theta1: float,
#     raw_theta0: float,
#     raw_theta1: float,
#     gd_metrics: dict,
# ) -> None:
#     """
#     Print a compact summary: thetas diff + main metrics.
#     """
#     print(f"Loaded {len(cars)} cars\n")

#     print("Raw (closed-form) θ:")
#     print(f"  theta0_raw = {raw_theta0}")
#     print(f"  theta1_raw = {raw_theta1}")

#     print("\nGradient descent θ:")
#     print(f"  theta0_gd  = {gd_theta0}")
#     print(f"  theta1_gd  = {gd_theta1}")

#     print("\nDifferences (raw - gd):")
#     print(f"  Δtheta0 = {raw_theta0 - gd_theta0:.10f}")
#     print(f"  Δtheta1 = {raw_theta1 - gd_theta1:.10f}")

#     print("\nGradient model metrics:")
#     print(f"  sum_error      : {gd_metrics['sum_error']:.3f}")
#     print(f"  SSE            : {gd_metrics['sse']:.3f}")
#     print(f"  MAE            : {gd_metrics['mae']:.3f}")
#     print(f"  RMSE           : {gd_metrics['rmse']:.3f}")
#     print(f"  max_error      : {gd_metrics['max_error']:.3f}")
#     print(f"  max_error^2    : {gd_metrics['max_sq_error']:.3f}")
#     print(f"  R^2            : {gd_metrics['r2'] * 100:.2f}%")
#     print()


# # ---------- Plots ----------

# def show_model_with_errors(
#     cars: list[dict],
#     theta0: float,
#     theta1: float,
#     title: str = "Model + errors",
# ) -> None:
#     """
#     Scatter of data + model line + vertical segments for errors.
#     """
#     xs = [car["mileage"] for car in cars]
#     ys = [car["price"] for car in cars]

#     # Predictions
#     y_hats = [theta0 + theta1 * x for x in xs]

#     x_min = min(xs)
#     x_max = max(xs)
#     x_line = [x_min, x_max]
#     y_line = [theta0 + theta1 * x_min,
#               theta0 + theta1 * x_max]

#     plt.figure()
#     plt.scatter(xs, ys, label="Data")

#     # Model line
#     plt.plot(x_line, y_line, label="Gradient descent model")

#     # Error segments
#     for x, y, y_hat in zip(xs, ys, y_hats):
#         plt.vlines(x, min(y, y_hat), max(y, y_hat))

#     plt.xlabel("Mileage")
#     plt.ylabel("Price")
#     plt.title(title)
#     plt.legend()
#     plt.grid(True)
#     plt.show()


# def show_learning_curve(cost_history: list[float]) -> None:
#     """
#     Plot cost J(theta) versus iteration, if history is available.
#     """
#     if not cost_history:
#         print("No cost history available, skipping learning curve.\n")
#         return

#     plt.figure()
#     plt.plot(range(len(cost_history)), cost_history)
#     plt.xlabel("Iteration")
#     plt.ylabel("Cost J(theta)")
#     plt.title("Learning curve (gradient descent)")
#     plt.grid(True)
#     plt.show()


# # ---------- Main ----------

# def main() -> None:
#     # Load model (theta + cost_history + path to dataset)
#     try:
#         gd_theta0, gd_theta1, cost_history, data_path = load_model()
#     except FileNotFoundError:
#         print(f"Model file {MODEL_PATH!r} not found. Run trainer.py first.")
#         return

#     # Load dataset used for training
#     try:
#         cars = trainer.load_csv(data_path)
#     except FileNotFoundError:
#         print(f"CSV file {data_path!r} not found. Check data_path in {MODEL_PATH}.")
#         return

#     # Compute closed-form thetas for comparison
#     raw_theta0, raw_theta1 = find_raw_theta(cars)

#     # Compute metrics only for gradient model (as décidé)
#     gd_metrics = compute_metrics(cars, gd_theta0, gd_theta1)

#     # Text summary
#     print_summary(cars, gd_theta0, gd_theta1, raw_theta0, raw_theta1, gd_metrics)

#     # Plots
#     show_learning_curve(cost_history)
#     show_model_with_errors(cars, gd_theta0, gd_theta1, title="Gradient descent model and errors")


# if __name__ == "__main__":
#     try:
#         main()
#     except KeyboardInterrupt:
#         print("\nInterrupted with Ctrl+C, goodbye!")
# checker.py

import json
import math
import matplotlib.pyplot as plt
import trainer


MODEL_PATH = trainer.MODEL_PATH


# ---------- Loading helpers ----------

def load_model(path: str = MODEL_PATH) -> tuple[float, float, list[float], str]:
    """
    Load theta0, theta1, cost_history and data_path from the JSON model file.
    """
    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)

    theta0 = float(data["theta0"])
    theta1 = float(data["theta1"])
    cost_history = data.get("cost_history", [])
    data_path = data.get("data_path", "data.csv")

    return theta0, theta1, cost_history, data_path


def find_raw_theta(cars: list[dict]) -> tuple[float, float]:
    """
    Closed-form solution for simple linear regression:
        theta1 = Σ(x - mean_x)*(y - mean_y) / Σ(x - mean_x)^2
        theta0 = mean_y - theta1 * mean_x
    """
    if not cars:
        raise ValueError("No data in CSV")

    xs = [car["mileage"] for car in cars]
    ys = [car["price"] for car in cars]
    m = len(xs)

    mean_x = sum(xs) / m
    mean_y = sum(ys) / m

    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mean_x
        dy = y - mean_y
        num += dx * dy
        den += dx * dx

    theta1 = num / den
    theta0 = mean_y - theta1 * mean_x
    return theta0, theta1


# ---------- Metrics ----------

def compute_metrics(cars: list[dict], theta0: float, theta1: float) -> dict:
    """
    Compute error metrics for a given (theta0, theta1) on the dataset.
    """
    if not cars:
        raise ValueError("No data for metrics")

    errors = []
    ys = []
    xs = []

    for car in cars:
        x = float(car["mileage"])
        y = float(car["price"])
        y_hat = theta0 + theta1 * x
        errors.append(y_hat - y)
        ys.append(y)
        xs.append(x)

    m = len(errors)
    sum_error = sum(errors)                       # global signed bias
    sse = sum(e * e for e in errors)             # internal, for RMSE & R²
    mae = sum(abs(e) for e in errors) / m        # Mean Absolute Error
    rmse = math.sqrt(sse / m)                    # Root Mean Squared Error
    max_error = max(abs(e) for e in errors)      # worst absolute error

    mean_y = sum(ys) / m
    sst = sum((y - mean_y) ** 2 for y in ys)     # Total Sum of Squares
    r2 = 1.0 - (sse / sst) if sst != 0 else 0.0  # coefficient of determination

    return {
        "sum_error": sum_error,
        "mae": mae,
        "rmse": rmse,
        "max_error": max_error,
        "r2": r2,
        "errors": errors,
        "xs": xs,
    }


def print_summary(
    cars: list[dict],
    gd_theta0: float,
    gd_theta1: float,
    raw_theta0: float,
    raw_theta1: float,
    gd_metrics: dict,
    raw_metrics: dict,
) -> None:
    """
    Print a compact summary: thetas diff + metrics for both models.
    """
    print(f"Loaded {len(cars)} cars\n")

    print("Raw (closed-form) θ:")
    print(f"  theta0_raw = {raw_theta0}")
    print(f"  theta1_raw = {raw_theta1}")

    print("\nGradient descent θ:")
    print(f"  theta0_gd  = {gd_theta0}")
    print(f"  theta1_gd  = {gd_theta1}")

    print("\nDifferences (raw - gd):")
    print(f"  Δtheta0 = {raw_theta0 - gd_theta0:.10f}")
    print(f"  Δtheta1 = {raw_theta1 - gd_theta1:.10f}")

    print("\nGradient model metrics:")
    print(f"  sum_error  : {gd_metrics['sum_error']:.3f}")
    print(f"  MAE        : {gd_metrics['mae']:.3f}")
    print(f"  RMSE       : {gd_metrics['rmse']:.3f}")
    print(f"  max_error  : {gd_metrics['max_error']:.3f}")
    print(f"  R^2        : {gd_metrics['r2'] * 100:.2f}%")

    print("\nRaw model metrics:")
    print(f"  sum_error  : {raw_metrics['sum_error']:.3f}")
    print(f"  MAE        : {raw_metrics['mae']:.3f}")
    print(f"  RMSE       : {raw_metrics['rmse']:.3f}")
    print(f"  max_error  : {raw_metrics['max_error']:.3f}")
    print(f"  R^2        : {raw_metrics['r2'] * 100:.2f}%")
    print()


# ---------- Plots ----------

def show_models_comparison(
    cars: list[dict],
    gd_theta0: float,
    gd_theta1: float,
    raw_theta0: float,
    raw_theta1: float,
    title: str = "Models comparison",
) -> None:
    """
    Scatter of data + 2 regression lines (gradient descent vs raw).
    """
    xs = [car["mileage"] for car in cars]
    ys = [car["price"] for car in cars]

    x_min = min(xs)
    x_max = max(xs)
    x_line = [x_min, x_max]

    gd_y_line = [gd_theta0 + gd_theta1 * x_min,
                 gd_theta0 + gd_theta1 * x_max]
    raw_y_line = [raw_theta0 + raw_theta1 * x_min,
                  raw_theta0 + raw_theta1 * x_max]

    plt.figure()
    plt.scatter(xs, ys, label="Data")
    plt.plot(x_line, gd_y_line, label="Gradient descent model")
    plt.plot(x_line, raw_y_line, linestyle="--", label="Raw model")

    plt.xlabel("Mileage")
    plt.ylabel("Price")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def show_residuals(xs: list[float], errors: list[float]) -> None:
    """
    Residual plot: error vs mileage for the gradient model.
    """
    plt.figure()
    plt.axhline(0, linestyle="--")  # line y=0 = perfect prediction
    plt.scatter(xs, errors, label="Residuals")

    plt.xlabel("Mileage")
    plt.ylabel("Prediction error (y_hat - y)")
    plt.title("Residuals vs mileage (gradient model)")
    plt.legend()
    plt.grid(True)
    plt.show()


def show_learning_curve(cost_history: list[float]) -> None:
    """
    Plot cost J(theta) versus iteration, if history is available.
    """
    if not cost_history:
        print("No cost history available, skipping learning curve.\n")
        return

    plt.figure()
    plt.plot(range(len(cost_history)), cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Cost J(theta)")
    plt.title("Learning curve (gradient descent)")
    plt.grid(True)
    plt.show()


# ---------- Main ----------

def main() -> None:
    # Load model (theta + cost_history + path to dataset)
    try:
        gd_theta0, gd_theta1, cost_history, data_path = load_model()
    except FileNotFoundError:
        print(f"Model file {MODEL_PATH!r} not found. Run trainer.py first.")
        return

    # Load dataset used for training
    try:
        cars = trainer.load_csv(data_path)
    except FileNotFoundError:
        print(f"CSV file {data_path!r} not found. Check data_path in {MODEL_PATH}.")
        return

    # Closed-form thetas for comparison
    raw_theta0, raw_theta1 = find_raw_theta(cars)

    # Metrics for both models
    gd_metrics = compute_metrics(cars, gd_theta0, gd_theta1)
    raw_metrics = compute_metrics(cars, raw_theta0, raw_theta1)

    # Text summary
    print_summary(cars, gd_theta0, gd_theta1, raw_theta0, raw_theta1,
                  gd_metrics, raw_metrics)

    # Graphs:
    # 1) Cost vs iteration
    show_learning_curve(cost_history)

    # 2) Data + both lines
    show_models_comparison(cars, gd_theta0, gd_theta1, raw_theta0, raw_theta1)

    # 3) Residuals for gradient model
    show_residuals(gd_metrics["xs"], gd_metrics["errors"])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted with Ctrl+C, goodbye!")
