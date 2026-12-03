# House Price Predictor (Streamlit)

Regression app: trains Random Forest / Gradient Boosting / Linear Regression
on synthetic housing data, shows R² and MAE, and predicts a price from your inputs.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Push `app.py`, `requirements.txt`, `README.md` to a GitHub repo.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create app -> pick repo, branch `main`, main file `app.py` -> Deploy.

## Use your own data
Replace `make_data()` with `pd.read_csv("your_file.csv")` and make sure it has a
`price` column plus the feature columns (or adjust the feature names in the form).
