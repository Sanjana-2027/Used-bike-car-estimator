# MotoValue — Used Vehicle Price Estimator

An attractive Streamlit project for estimating used car and bike prices. Includes local registration/login, a scikit-learn regression model, test metrics, market visualizations, feature importance, and an optional asking-price checker.

## Quick start

1. Install Python 3.10 or newer.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

4. Install packages and launch:

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

5. Choose **Create account**, register, then sign in.

## What's inside

- `app.py` — Streamlit UI, authentication, model training, prediction, charts.
- `data/used_vehicles.csv` — 1,980 generated sample records covering 55 car and bike models across 19 brands.
- `requirements.txt` — dependencies.
- `users.db` — created on first run; stores local user records and password hashes.

The sample rows are synthetic, use indicative India-market price bands, and are intended for demonstrating the project flow. They are not live listings or verified transaction prices. For meaningful price estimates, replace the CSV with a licensed real dataset while keeping the same column names: `brand`, `model`, `year`, `km_driven`, `fuel`, `owner`, `transmission`, `price_lakh`, `vehicle_type`.

The app includes an Explore vehicles page with type, brand, model search, and price filters. The estimator scopes brands and models by car or bike and presents fuel choices found for the selected model.

## Notes

The app uses a Random Forest regression pipeline with one-hot encoding. It reports holdout MAE and R², and shows model feature importance. The displayed price band is an indicative ±10% around the predicted value. Account data lives in the local `users.db` file; this simple local authentication setup is for a class/demo project, not production multi-user hosting.
