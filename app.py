"""app.py - 따릉이 (Seoul bike) Ride Planner.

A terminal program that loads the trained model (model.joblib)
and predicts how many bikes will be rented in an hour.

Run:  python app.py
"""
import datetime
import math
import os
import sys

import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")


def load_model():
    """Load the saved model file made by train_model.py."""
    if not os.path.exists(MODEL_PATH):
        print("model.joblib was not found. Run 'python train_model.py' first.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


BUNDLE = load_model()
MODEL = BUNDLE["model"]
FEATURES = BUNDLE["features"]


# ---------- Helpers that ask the user for input ----------

def ask_number(prompt, low, high, default=None):
    """Keep asking until the user types a number between low and high."""
    hint = f" [Enter = {default}]" if default is not None else ""
    while True:
        text = input(f"{prompt} ({low} to {high}){hint}: ").strip()
        if text == "" and default is not None:
            return default
        try:
            value = float(text)
        except ValueError:
            print("  Please type a number.")
            continue
        if low <= value <= high:
            return value
        print(f"  Please type a number between {low} and {high}.")


def ask_date():
    """Ask for a date as YYYY-MM-DD. Pressing Enter means today."""
    today = datetime.date.today()
    while True:
        text = input(f"Date as YYYY-MM-DD [Enter = today, {today}]: ").strip()
        if text == "":
            return today
        try:
            return datetime.date.fromisoformat(text)
        except ValueError:
            print("  Please use the format YYYY-MM-DD, for example 2026-12-01.")


def ask_yes_no(prompt):
    """Ask a yes/no question. Returns True for yes."""
    while True:
        text = input(f"{prompt} (y/n) [Enter = n]: ").strip().lower()
        if text in ("", "n", "no"):
            return False
        if text in ("y", "yes"):
            return True
        print("  Please type y or n.")


def ask_weather_extras():
    """Ask for the weather details that do not change much during a day."""
    humidity = ask_number("Humidity in %", 0, 100, 50)
    wind = ask_number("Wind speed in m/s", 0, 15, 1.5)
    rain = ask_number("Rainfall in mm per hour", 0, 50, 0)
    snow = ask_number("Snowfall in cm per hour", 0, 20, 0)
    return humidity, wind, rain, snow


# ---------- Prediction ----------

def predict_many(rows):
    """Predict bike rentals for a list of input dictionaries. Returns a list of whole numbers."""
    table = pd.DataFrame(rows)[FEATURES]  # same column order as in training
    predictions = MODEL.predict(table)
    return [max(0, int(round(p))) for p in predictions]


def make_row(date, hour, temp, humidity, wind, rain, snow, holiday):
    """Build one model input from what the user typed."""
    return {
        "hour": hour,
        "month": date.month,
        "weekday": date.weekday(),
        "is_holiday": int(holiday),
        "temp": temp,
        "humidity": humidity,
        "wind": wind,
        "rain": rain,
        "snow": snow,
    }


# ---------- Feature A: demand prediction ----------

def feature_a_predict():
    """Feature A: predict how many bikes will be rented in one hour."""
    print("\n--- Predict bike demand ---")
    date = ask_date()
    hour = int(ask_number("Hour of day, 0-23 (14 = 2 PM)", 0, 23))
    holiday = ask_yes_no("Is it a public holiday?")
    temp = ask_number("Temperature in C", -25, 45)
    humidity, wind, rain, snow = ask_weather_extras()

    row = make_row(date, hour, temp, humidity, wind, rain, snow, holiday)
    demand = predict_many([row])[0]
    print(f"\nExpected rentals at {hour:02d}:00 on {date}: about {demand} bikes")
    print(f"(The model is typically off by about {BUNDLE['test_rmse']:.0f} bikes.)")


# ---------- Feature B: best hour to ride ----------

def feature_b_best_hour():
    """Feature B: predict all 24 hours of a day and show the busiest and quietest hours."""
    print("\n--- Best hour to ride ---")
    date = ask_date()
    holiday = ask_yes_no("Is it a public holiday?")
    t_min = ask_number("Lowest temperature of the day in C", -25, 45)
    t_max = ask_number("Highest temperature of the day in C", t_min, 45)
    humidity, wind, rain, snow = ask_weather_extras()

    # Make a smooth temperature curve: coldest at 3 AM, warmest at 3 PM
    middle = (t_min + t_max) / 2
    swing = (t_max - t_min) / 2
    rows = []
    for hour in range(24):
        temp = middle + swing * math.cos(2 * math.pi * (hour - 15) / 24)
        rows.append(make_row(date, hour, temp, humidity, wind, rain, snow, holiday))
    demand = predict_many(rows)

    print(f"\nPredicted rentals for every hour on {date}:")
    biggest = max(max(demand), 1)
    for hour in range(24):
        bar = "#" * int(demand[hour] / biggest * 30)
        print(f"  {hour:02d}:00  {demand[hour]:5d}  {bar}")

    # Only look at hours when people actually ride (6 AM to 10 PM)
    daytime = list(range(6, 23))
    by_demand = sorted(daytime, key=lambda h: demand[h])
    print("\nBusiest hours (bikes may run out at stations):")
    for hour in reversed(by_demand[-3:]):
        print(f"  {hour:02d}:00  about {demand[hour]} rentals")
    print("Quietest daytime hours (easiest to find a bike):")
    for hour in by_demand[:3]:
        print(f"  {hour:02d}:00  about {demand[hour]} rentals")


# ---------- Feature C: ride score ----------

def score_label(score):
    """Turn a 0-100 score into a short message."""
    if score >= 70:
        return "Great time to ride!"
    if score >= 40:
        return "OK to ride."
    if score >= 15:
        return "Not a great time to ride."
    return "Skip it if you can."


def feature_c_ride_score():
    """Feature C: compare the predicted demand with a typical hour and give a 0-100 score."""
    print("\n--- Ride score ---")
    date = ask_date()
    hour = int(ask_number("Hour of day, 0-23 (14 = 2 PM)", 0, 23))
    holiday = ask_yes_no("Is it a public holiday?")
    temp = ask_number("Temperature in C", -25, 45)
    humidity, wind, rain, snow = ask_weather_extras()

    row = make_row(date, hour, temp, humidity, wind, rain, snow, holiday)
    demand = predict_many([row])[0]

    # Score = how many percent of normal hours have LOWER demand than this prediction
    levels = BUNDLE["demand_percentiles"]
    score = sum(1 for level in levels if level <= demand) - 1
    score = max(0, min(100, score))

    print(f"\nPredicted rentals: about {demand} bikes")
    print(f"Ride score: {score} / 100  ->  {score_label(score)}")

    # Simple tips based on the weather the user typed
    tips = []
    if rain > 0:
        tips.append("It is raining: bring a raincoat and ride slowly.")
    if snow > 0:
        tips.append("Snow or ice: roads are slippery, consider the subway.")
    if temp <= 0:
        tips.append("Freezing: wear gloves and a warm layer.")
    if temp >= 30:
        tips.append("Hot: bring water and avoid long rides.")
    if wind >= 6:
        tips.append("Strong wind: expect a harder ride.")
    for tip in tips:
        print("Tip:", tip)


# ---------- Main menu ----------

def main():
    print("=" * 40)
    print("   따릉이 Ride Planner")
    print(f"   Model: {BUNDLE['model_name']} (test R2 = {BUNDLE['test_r2']:.2f})")
    print("=" * 40)
    while True:
        print("\n1. Predict bike demand")
        print("2. Find the best hour to ride")
        print("3. Ride score")
        print("0. Quit")
        choice = input("Choose a number: ").strip()
        if choice == "1":
            feature_a_predict()
        elif choice == "2":
            feature_b_best_hour()
        elif choice == "3":
            feature_c_ride_score()
        elif choice == "0":
            print("Bye!")
            break
        else:
            print("Please type 0, 1, 2 or 3.")


if __name__ == "__main__":
    main()