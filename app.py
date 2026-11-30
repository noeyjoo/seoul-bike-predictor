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


# ---------- Main menu ----------

def main():
    print("=" * 40)
    print("   따릉이 Ride Planner")
    print(f"   Model: {BUNDLE['model_name']} (test R2 = {BUNDLE['test_r2']:.2f})")
    print("=" * 40)
    while True:
        print("\n1. Predict bike demand")
        print("0. Quit")
        choice = input("Choose a number: ").strip()
        if choice == "1":
            feature_a_predict()
        elif choice == "0":
            print("Bye!")
            break
        else:
            print("Please type 0 or 1.")


if __name__ == "__main__":
    main()