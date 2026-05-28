# Car Price Prediction with Machine Learning

This project trains a regression model to predict used car selling prices using car-related features and feature engineering.

## Project workflow

- Load and preprocess the dataset
- Engineer features such as brand goodwill, horsepower, mileage estimate, age, and mileage per year
- Encode categorical variables and scale numeric data
- Train a Random Forest regression model
- Evaluate performance with RMSE, R2, and cross-validation
- Generate visual outputs for correlation, feature importance, prediction accuracy, and residuals

## Files

- `car data.csv`: source dataset
- `car_price_prediction.py`: training and evaluation script
- `requirements.txt`: package dependencies
- `README.md`: project overview
- `output/`: generated evaluation images and model

## Usage

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the script:

```bash
python car_price_prediction.py
```

3. View outputs in `output/`: images, evaluation results, and saved model
