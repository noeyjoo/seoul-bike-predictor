# 따릉이 Ride Planner

A terminal program that predicts how many Seoul public bikes (따릉이) will be rented in an hour, using a machine learning regression model.

## Features
1. Predict bike demand for a date, hour and weather
2. Find the best hour to ride (predictions for all 24 hours)
3. Ride score (0-100) with weather tips

## Dataset
Seoul Bike Sharing Demand, UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand (CC BY 4.0)

## Model
Seoul-Bike-Predicor trained on 80% of the data.
Test R2 = 0.921, RMSE = 175.7 bikes.

## How to run
1. Install Python 3 and download this repo
2. Install libraries: `pip install -r requirements.txt`
3. (Optional) retrain the model: `python train_model.py`
4. Start the app: `python app.py`

## Files
- `explore.py`: data exploration and charts
- `train_model.py`: cleaning, model comparison, tuning, saves model.joblib
- `app.py`: the terminal app that loads model.joblib
- `data/SeoulBikeData.csv`: dataset