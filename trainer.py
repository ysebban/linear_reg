import json



MODEL_PATH = "theta.json"

def compute_scale(cars:list[dict]) -> float :
    max_mile = max(car["mileage"] for car in cars)
    if max_mile == 0:
        return 1.0
    power = len(str(int(max_mile))) - 1
    return 10.0 ** power 

def train_model(cars: list[dict], learning_rate: float = 1e-3, iterations: int = 100000) -> tuple[float, float]:
    theta0 = 0.0
    theta1 = 0.0

    m = len(cars)
    if m == 0:
        raise ValueError("No data: cars list is empty")
    scale = compute_scale(cars)
    for _ in range(iterations):
        sum_error = 0.0
        sum_error_x = 0.0

        for car in cars:
            x = float(car["mileage"]) / scale  # <-- scaled mileage
            y = float(car["price"])

            y_guess = theta0 + theta1 * x
            error = y_guess - y

            sum_error += error
            sum_error_x += error * x

        tmp_theta0 = learning_rate * (sum_error / m)
        tmp_theta1 = learning_rate * (sum_error_x / m)

        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

    return theta0, theta1/scale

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
    #RPL to get model_path
    while True:
        data_path = input("Which dataset do you want your model to be trained on?\n")
        try:
            cars = load_csv(data_path)
            break
        except FileNotFoundError:
            print("Error loading csv, please try again.\n")
    
    #Debug print
    print(f"Loaded {len(cars)} cars\n")
    for car in cars:
        print(f"Price : {car['price']} | Mileage : {car['mileage']}")
    
    #Actual model being trained
    theta0 ,theta1 = train_model(cars)
    print(f"\nTrained model: theta0 = {theta0}, theta1 = {theta1}")
    model = {"theta0": theta0, "theta1": theta1, "data_path":data_path}

    # JSON write
    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(model, f)

    print(f"Model saved to {MODEL_PATH}")
    
if __name__ == "__main__" : 
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted with Ctrl+C, goodbye!")
