import json

JSON_PATH = "theta.json"

def load_theta(path: str = JSON_PATH) -> tuple[float, float] :
    try: 
        with open(path, "r", encoding="utf8") as f : 
            data = json.load(f)
            theta0 = float(data["theta0"])
            theta1 = float(data["theta1"])
            return theta0, theta1
    except FileNotFoundError :
        print (
            "File theta.json not found. \n"
            "Try to run trainer.py first \n"
            "Theta0 and Theta1 respectivly set to 0 , (price = 0 anyway) \n"
        )
        return 0.0, 0.0
    except (json.JSONDecodeError, KeyError, ValueError) : 
        print(
            "Error reading theta.json (bad format or values)\n"
            "Try to run trainer.py again \n"
            "Theta0 and Theta1 respectivly set to 0 , (price = 0 anyway) \n"
        )
        return 0.0 , 0.0

def main() -> None :
    theta0,theta1 = load_theta()
    while True:
        response = input("Enter a mileage , or type 'exit' to quit : ")
        if response.lower() == 'exit' or response.lower() == 'q':
            print("GoodBye!")
            break
        try : 
            mileage = float(response)
        except ValueError :
            print("Mileage must be a number (int or float).")
            continue 
        if mileage < 0 :
            print("Mileage must be >= 0 .")
            continue
        price = theta0 + theta1 * mileage
        print(f"Price for given mileage should be : {price:.2f} $")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted with Ctrl+C, goodbye!")
