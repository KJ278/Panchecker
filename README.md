# Stock Market Prediction App for Commodities

This project is a lightweight, no-dependency web app for forecasting commodity prices.

## What it does

- Lets you choose from: Gold, Silver, Crude Oil, Natural Gas, Corn, and Wheat
- Uses a simple linear-regression baseline over recent price history
- Predicts the next closing price
- Computes a holdout MAE score
- Displays a trend label (Bullish/Bearish) and mini chart

## Run locally

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

## Run tests

```bash
python -m unittest discover -s tests
```

## Notes

This is an educational baseline model and **not** financial advice.
