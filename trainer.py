import json

MODEL_PATH = "theta.json"

def compute_scale(cars:list[dict]) -> float :
    max_mile = max(car["mileage"] for car in cars)
    if max_mile == 0:
        return 1.0
    power = len(str(int(max_mile))) - 1
    return float(10.0 ** power) 

def train_model(
    cars: list[dict],
    learning_rate: float = 1e-3,
    num_iterations: int = 100_000,
) -> tuple[float, float, list[float]]:
    """
    Gradient descent as in the subject:
        tmp_theta0 = learningRate * (1/m) * Σ( estimatePrice(mileage[i]) - price[i] )
        tmp_theta1 = learningRate * (1/m) * Σ( estimatePrice(mileage[i]) - price[i] ) * mileage[i]
    """
    theta0 = 0.0
    theta1_scaled = 0.0

    m = len(cars)
    if m == 0:
        raise ValueError("No data: cars list is empty")
    scale = compute_scale(cars)

    # To store J(theta) for each iteration (for convergence curve)
    cost_history: list[float] = []

    for _ in range(num_iterations):
        # ----- Sums over the whole dataset (as in the subject) -----
        sum_errors = 0.0             # Σ(estimatePrice - price)
        sum_errors_times_x = 0.0     # Σ(estimatePrice - price) * x_scaled
        sum_squared_errors = 0.0     # Σ(estimatePrice - price)^2  (for cost)

        # Loop over all training examples
        for car in cars:
            mileage = float(car["mileage"])
            price = float(car["price"])

            # Scale so no overflow
            x_scaled = mileage / scale

            # Hypothesis
            estimate_price = theta0 + theta1_scaled * x_scaled

            # Error of the said car price
            error = estimate_price - price

            # Accumulate sums for the gradients
            sum_errors += error
            sum_errors_times_x += error * x_scaled
            sum_squared_errors += error * error

        # Gradients (1/m * Σ(...))
        gradient_theta0 = sum_errors / m
        gradient_theta1 = sum_errors_times_x / m

        tmp_theta0 = learning_rate * gradient_theta0
        tmp_theta1 = learning_rate * gradient_theta1

        theta0 -= tmp_theta0
        theta1_scaled -= tmp_theta1

        # ----- Cost function J(theta) = (1 / (2m)) * Σ error^2 -----
        cost = (1.0 / (2.0 * m)) * sum_squared_errors
        cost_history.append(cost)

    # Convert back
    theta1 = theta1_scaled / scale

    return theta0, theta1, cost_history


def load_csv(path: str) -> list[dict] : 
    cars = []

    with open(path, "r", encoding="utf8") as f : 
        header = f.readline()

        for line in f : 
            line = line.strip()
            if not line : #empty line
                continue
            
            parts = line.split(",")
            if len(parts) != 2 :
                print(f"Warning: skipping bad line: {line!r}")
                continue
            mileage_str, price_str = parts

            try : 
                mileage = int(mileage_str)
                price = int(price_str)
            except ValueError : 
                print(f"Warning : Value Error , skpping bad line: {line!r}")
                continue
            car = {
                "mileage":mileage,
                "price":price,
            }
            cars.append(car)
    return cars

def main()->None:
    
    csv_path = "data.csv"
    cars = load_csv(csv_path)
    
    #Debug print
    # print(f"Loaded {len(cars)} cars\n")
    # for car in cars:
    #     print(f"Price : {car['price']} | Mileage : {car['mileage']}")
    
    #Actual model being trained
    theta0 ,theta1, cost_history = train_model(cars)
    print(f"\nTrained model: theta0 = {theta0}, theta1 = {theta1}")
    model = {"theta0": theta0, "theta1": theta1, "cost_history":cost_history, "data_path":csv_path}

    # JSON write
    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(model, f)

    print(f"Model saved to {MODEL_PATH}")
    
if __name__ == "__main__" : 
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted with Ctrl+C, goodbye!")
