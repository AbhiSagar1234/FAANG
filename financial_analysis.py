import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.statespace.sarimax import SARIMAX
from cmdstanpy import CmdStanModel
import warnings
import os

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 80)
print("FINANCIAL DATA ANALYSIS")
print("=" * 80)

# Step 1: Load and preprocess data
print("\n1. Loading and preprocessing data...")

def load_and_clean(filepath):
    """Load CSV, parse dates, keep Date/Close/Volume, drop invalid rows"""
    df = pd.read_csv(filepath, parse_dates=['Date'])
    # Remove timezone if present
    if df['Date'].dt.tz is not None:
        df['Date'] = df['Date'].dt.tz_localize(None)
    # Keep only Date, Close, Volume
    df = df[['Date', 'Close', 'Volume']].copy()
    # Convert to numeric, coercing errors to NaN
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')
    # Drop rows with missing or non-numeric values
    df = df.dropna(subset=['Close', 'Volume'])
    return df

netflix = load_and_clean('Netflix.csv')
microsoft = load_and_clean('Microsoft.csv')
google = load_and_clean('Google.csv')

print(f"Netflix: {len(netflix)} rows")
print(f"Microsoft: {len(microsoft)} rows")
print(f"Google: {len(google)} rows")

# Step 2: Inner join on Date
print("\n2. Inner joining datasets on Date...")

# Rename columns to include company names
netflix = netflix.rename(columns={'Close': 'Netflix_Close', 'Volume': 'Netflix_Volume'})
microsoft = microsoft.rename(columns={'Close': 'Microsoft_Close', 'Volume': 'Microsoft_Volume'})
google = google.rename(columns={'Close': 'Google_Close', 'Volume': 'Google_Volume'})

# Inner join on Date
data = netflix.merge(microsoft, on='Date', how='inner')
data = data.merge(google, on='Date', how='inner')

# Sort by Date ascending
data = data.sort_values('Date').reset_index(drop=True)

print(f"Merged dataset: {len(data)} rows (shared trading days)")
print(f"Date range: {data['Date'].min()} to {data['Date'].max()}")

# Step 3: Calculate daily returns (100 * percentage change)
print("\n3. Calculating daily returns...")

data['Netflix_Return'] = 100 * data['Netflix_Close'].pct_change()
data['Microsoft_Return'] = 100 * data['Microsoft_Close'].pct_change()
data['Google_Return'] = 100 * data['Google_Close'].pct_change()

# Drop first row (missing returns after differencing)
data = data.dropna(subset=['Netflix_Return', 'Microsoft_Return', 'Google_Return'])
data = data.reset_index(drop=True)

print(f"Data after returns calculation: {len(data)} rows")

# Step 4: Granger causality tests with lag 5
print("\n4. Running Granger causality tests with lag 5...")

# Test: Microsoft returns -> Netflix returns
msft_to_nflx = grangercausalitytests(
    data[['Netflix_Return', 'Microsoft_Return']].values,
    maxlag=5,
    verbose=False
)
# P-value for lag 5 (F-test)
msft_to_nflx_pvalue = msft_to_nflx[5][0]['ssr_ftest'][1]

# Test: Google returns -> Microsoft returns
goog_to_msft = grangercausalitytests(
    data[['Microsoft_Return', 'Google_Return']].values,
    maxlag=5,
    verbose=False
)
# P-value for lag 5 (F-test)
goog_to_msft_pvalue = goog_to_msft[5][0]['ssr_ftest'][1]

print(f"P-value (Microsoft -> Netflix): {msft_to_nflx_pvalue:.4f}")
print(f"P-value (Google -> Microsoft): {goog_to_msft_pvalue:.4f}")

# Step 5: Bayesian regression using Stan
print("\n5. Fitting Bayesian regression models using Stan/CmdStanPy...")

# Create Stan model code
stan_code = """
data {
  int<lower=0> N;
  vector[N] y;
  vector[N] x1;
  vector[N] x2;
}
parameters {
  real alpha;
  real beta1;
  real beta2;
  real<lower=0> sigma;
}
model {
  // Priors
  alpha ~ normal(0, 10);
  beta1 ~ normal(0, 10);
  beta2 ~ normal(0, 10);
  sigma ~ normal(0, 1);  // HalfNormal(1)

  // Likelihood
  y ~ normal(alpha + beta1 * x1 + beta2 * x2, sigma);
}
"""

# Write Stan model to file
with open('bayes_regression.stan', 'w') as f:
    f.write(stan_code)

# Compile Stan model
model = CmdStanModel(stan_file='bayes_regression.stan')

# Prepare data for all three models
returns_data = {
    'N': len(data),
    'Netflix': data['Netflix_Return'].values,
    'Microsoft': data['Microsoft_Return'].values,
    'Google': data['Google_Return'].values
}

# Model 1: Netflix ~ Microsoft + Google
print("  Fitting Model 1: Netflix ~ Microsoft + Google")
stan_data_1 = {
    'N': returns_data['N'],
    'y': returns_data['Netflix'],
    'x1': returns_data['Microsoft'],
    'x2': returns_data['Google']
}
fit_1 = model.sample(
    data=stan_data_1,
    chains=4,
    iter_warmup=1000,
    iter_sampling=1000,
    adapt_delta=0.9,
    max_treedepth=12,
    seed=42,
    show_console=False
)

# Model 2: Microsoft ~ Netflix + Google
print("  Fitting Model 2: Microsoft ~ Netflix + Google")
stan_data_2 = {
    'N': returns_data['N'],
    'y': returns_data['Microsoft'],
    'x1': returns_data['Netflix'],
    'x2': returns_data['Google']
}
fit_2 = model.sample(
    data=stan_data_2,
    chains=4,
    iter_warmup=1000,
    iter_sampling=1000,
    adapt_delta=0.9,
    max_treedepth=12,
    seed=42,
    show_console=False
)

# Model 3: Google ~ Netflix + Microsoft
print("  Fitting Model 3: Google ~ Netflix + Microsoft")
stan_data_3 = {
    'N': returns_data['N'],
    'y': returns_data['Google'],
    'x1': returns_data['Netflix'],
    'x2': returns_data['Microsoft']
}
fit_3 = model.sample(
    data=stan_data_3,
    chains=4,
    iter_warmup=1000,
    iter_sampling=1000,
    adapt_delta=0.9,
    max_treedepth=12,
    seed=42,
    show_console=False
)

# Extract posterior means
netflix_beta1 = fit_1.stan_variable('beta1').mean()
netflix_beta2 = fit_1.stan_variable('beta2').mean()
microsoft_beta1 = fit_2.stan_variable('beta1').mean()
microsoft_beta2 = fit_2.stan_variable('beta2').mean()
google_beta1 = fit_3.stan_variable('beta1').mean()
google_beta2 = fit_3.stan_variable('beta2').mean()

print(f"  Netflix model - beta_Microsoft: {netflix_beta1:.4f}")
print(f"  Netflix model - beta_Google: {netflix_beta2:.4f}")
print(f"  Microsoft model - beta_Netflix: {microsoft_beta1:.4f}")
print(f"  Microsoft model - beta_Google: {microsoft_beta2:.4f}")
print(f"  Google model - beta_Netflix: {google_beta1:.4f}")
print(f"  Google model - beta_Microsoft: {google_beta2:.4f}")

# Step 6: SARIMAX models with forecasting
print("\n6. Building SARIMAX models and generating 7-day forecasts...")

# Prepare exogenous variable: standardized log(Volume)
data['Netflix_LogVolume'] = np.log(data['Netflix_Volume'])
data['Microsoft_LogVolume'] = np.log(data['Microsoft_Volume'])
data['Google_LogVolume'] = np.log(data['Google_Volume'])

# Standardize log volumes
data['Netflix_LogVolume_Std'] = (data['Netflix_LogVolume'] - data['Netflix_LogVolume'].mean()) / data['Netflix_LogVolume'].std()
data['Microsoft_LogVolume_Std'] = (data['Microsoft_LogVolume'] - data['Microsoft_LogVolume'].mean()) / data['Microsoft_LogVolume'].std()
data['Google_LogVolume_Std'] = (data['Google_LogVolume'] - data['Google_LogVolume'].mean()) / data['Google_LogVolume'].std()

# Fit SARIMAX models with order (1,1,1) and constant trend
print("  Fitting SARIMAX for Netflix...")
sarimax_netflix = SARIMAX(
    data['Netflix_Close'],
    exog=data['Netflix_LogVolume_Std'],
    order=(1, 1, 1),
    trend='c'
).fit(disp=False)

print("  Fitting SARIMAX for Microsoft...")
sarimax_microsoft = SARIMAX(
    data['Microsoft_Close'],
    exog=data['Microsoft_LogVolume_Std'],
    order=(1, 1, 1),
    trend='c'
).fit(disp=False)

print("  Fitting SARIMAX for Google...")
sarimax_google = SARIMAX(
    data['Google_Close'],
    exog=data['Google_LogVolume_Std'],
    order=(1, 1, 1),
    trend='c'
).fit(disp=False)

# Get in-sample fitted values
data['Netflix_Fitted'] = sarimax_netflix.fittedvalues
data['Microsoft_Fitted'] = sarimax_microsoft.fittedvalues
data['Google_Fitted'] = sarimax_google.fittedvalues

# Forecast 7 steps ahead with last log volume value
last_netflix_logvol = data['Netflix_LogVolume_Std'].iloc[-1]
last_microsoft_logvol = data['Microsoft_LogVolume_Std'].iloc[-1]
last_google_logvol = data['Google_LogVolume_Std'].iloc[-1]

# Create exogenous data for forecast (hold at last value)
exog_forecast_netflix = np.array([[last_netflix_logvol]] * 7)
exog_forecast_microsoft = np.array([[last_microsoft_logvol]] * 7)
exog_forecast_google = np.array([[last_google_logvol]] * 7)

# Generate forecasts
forecast_netflix = sarimax_netflix.forecast(steps=7, exog=exog_forecast_netflix)
forecast_microsoft = sarimax_microsoft.forecast(steps=7, exog=exog_forecast_microsoft)
forecast_google = sarimax_google.forecast(steps=7, exog=exog_forecast_google)

# Report 7th day forecast
netflix_day7 = forecast_netflix.iloc[6]
microsoft_day7 = forecast_microsoft.iloc[6]
google_day7 = forecast_google.iloc[6]

print(f"  Netflix 7-day forecast: {netflix_day7:.4f}")
print(f"  Microsoft 7-day forecast: {microsoft_day7:.4f}")
print(f"  Google 7-day forecast: {google_day7:.4f}")

# Step 7: Create time series plot
print("\n7. Creating time series visualization...")

# Create forecast dates (next 7 NYSE trading days)
last_date = data['Date'].iloc[-1]
forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=7)

# Create figure with 3 subplots
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

companies = ['Netflix', 'Microsoft', 'Google']
forecasts = [forecast_netflix, forecast_microsoft, forecast_google]
colors = ['red', 'green', 'blue']

for i, (company, forecast, color) in enumerate(zip(companies, forecasts, colors)):
    ax = axes[i]

    # Plot actual values
    ax.plot(data['Date'], data[f'{company}_Close'],
            label='Actual', color=color, linewidth=1.5, alpha=0.7)

    # Plot fitted values
    ax.plot(data['Date'], data[f'{company}_Fitted'],
            label='Fitted', color='orange', linewidth=1.5, alpha=0.7, linestyle='--')

    # Plot forecast
    ax.plot(forecast_dates, forecast.values,
            label='7-Day Forecast', color='purple', linewidth=2, marker='o', markersize=4)

    # Add vertical line at forecast start
    ax.axvline(x=last_date, color='gray', linestyle=':', linewidth=1, alpha=0.5)

    ax.set_ylabel(f'{company} Close Price ($)', fontsize=11)
    ax.set_title(f'{company} Stock Price: Actual, Fitted, and 7-Day Forecast', fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

axes[2].set_xlabel('Date', fontsize=11)
plt.tight_layout()
plt.savefig('financial_forecast_plot.png', dpi=300, bbox_inches='tight')
print("  Plot saved as 'financial_forecast_plot.png'")

# Final Summary Report
print("\n" + "=" * 80)
print("FINAL RESULTS SUMMARY")
print("=" * 80)

print("\n--- GRANGER CAUSALITY TEST RESULTS (Lag 5) ---")
print(f"P-value (Microsoft -> Netflix): {msft_to_nflx_pvalue:.4f}")
print(f"P-value (Google -> Microsoft): {goog_to_msft_pvalue:.4f}")

print("\n--- BAYESIAN REGRESSION POSTERIOR MEANS ---")
print(f"Netflix model - beta_Microsoft: {netflix_beta1:.4f}")
print(f"Netflix model - beta_Google: {netflix_beta2:.4f}")
print(f"Microsoft model - beta_Netflix: {microsoft_beta1:.4f}")
print(f"Microsoft model - beta_Google: {microsoft_beta2:.4f}")
print(f"Google model - beta_Netflix: {google_beta1:.4f}")
print(f"Google model - beta_Microsoft: {google_beta2:.4f}")

print("\n--- SARIMAX 7-DAY FORECASTS (Day 7) ---")
print(f"Netflix forecast (day 7): {netflix_day7:.4f}")
print(f"Microsoft forecast (day 7): {microsoft_day7:.4f}")
print(f"Google forecast (day 7): {google_day7:.4f}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
