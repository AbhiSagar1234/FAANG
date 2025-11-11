import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STEP 1: Read and preprocess each CSV file
# ============================================================================

def preprocess_stock_data(filepath, company_name):
    """
    Read CSV, parse dates as UTC, keep Date/Close/Volume,
    convert to numeric, drop invalid rows, remove duplicates
    """
    # Read CSV
    df = pd.read_csv(filepath)

    # Parse Date as timezone-aware datetime in UTC
    df['Date'] = pd.to_datetime(df['Date'], utc=True)

    # Keep only Date, Close, Volume
    df = df[['Date', 'Close', 'Volume']].copy()

    # Convert Close and Volume to numeric
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')

    # Drop rows where Close or Volume are missing or non-positive
    df = df.dropna(subset=['Close', 'Volume'])
    df = df[(df['Close'] > 0) & (df['Volume'] > 0)]

    # Remove duplicate dates, keeping the last occurrence
    df = df.drop_duplicates(subset=['Date'], keep='last')

    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)

    # Compute daily log returns: ln(Close_t / Close_t-1)
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))

    # Drop the first row (missing return)
    df = df.dropna(subset=['log_return'])

    # Rename columns to include company name
    df = df.rename(columns={
        'log_return': f'{company_name}_return',
        'Close': f'{company_name}_close',
        'Volume': f'{company_name}_volume'
    })

    return df

print("Reading and preprocessing data...")
google_df = preprocess_stock_data('Google.csv', 'Google')
microsoft_df = preprocess_stock_data('Microsoft.csv', 'Microsoft')
netflix_df = preprocess_stock_data('Netflix.csv', 'Netflix')

print(f"Google: {len(google_df)} rows after preprocessing")
print(f"Microsoft: {len(microsoft_df)} rows after preprocessing")
print(f"Netflix: {len(netflix_df)} rows after preprocessing")

# ============================================================================
# STEP 2: Create aligned dataset (inner join on Date)
# ============================================================================

print("\nCreating aligned dataset...")

# Merge on Date (inner join)
aligned = google_df[['Date', 'Google_return']].merge(
    microsoft_df[['Date', 'Microsoft_return']],
    on='Date',
    how='inner'
)
aligned = aligned.merge(
    netflix_df[['Date', 'Netflix_return']],
    on='Date',
    how='inner'
)

# Sort by date ascending
aligned = aligned.sort_values('Date').reset_index(drop=True)

print(f"Aligned dataset: {len(aligned)} rows")
print(f"Date range: {aligned['Date'].min()} to {aligned['Date'].max()}")

# ============================================================================
# TASK 1: Mean daily log returns
# ============================================================================

print("\n" + "="*80)
print("TASK 1: Mean Daily Log Returns")
print("="*80)

mean_google = aligned['Google_return'].mean()
mean_microsoft = aligned['Microsoft_return'].mean()
mean_netflix = aligned['Netflix_return'].mean()

print(f"Google mean return: {mean_google:.4f}")
print(f"Microsoft mean return: {mean_microsoft:.4f}")
print(f"Netflix mean return: {mean_netflix:.4f}")

means = {
    'Google': mean_google,
    'Microsoft': mean_microsoft,
    'Netflix': mean_netflix
}

highest_company = max(means, key=means.get)
highest_mean = means[highest_company]

print(f"\n➤ Company with highest mean daily log return: {highest_company}")
print(f"➤ Highest mean value: {highest_mean:.4f}")

# ============================================================================
# TASK 2: Rolling Volatility and CUSUM Change Point Detection
# ============================================================================

print("\n" + "="*80)
print("TASK 2: Rolling Volatility and CUSUM Change Points")
print("="*80)

def compute_rolling_volatility_and_cusum(df, return_col, company_name):
    """
    Compute 30-day rolling volatility, standardize, apply CUSUM
    """
    # Make a copy to work with
    data = df[['Date', return_col]].copy()

    # Compute 30-day rolling volatility
    data['rolling_vol'] = data[return_col].rolling(
        window=30,
        min_periods=30
    ).std(ddof=0)

    # Drop rows where rolling_vol is NaN
    data = data.dropna(subset=['rolling_vol']).reset_index(drop=True)

    # Standardize using z-scores
    mean_vol = data['rolling_vol'].mean()
    std_vol = data['rolling_vol'].std(ddof=0)
    data['z_vol'] = (data['rolling_vol'] - mean_vol) / std_vol

    # CUSUM parameters
    k = 0.5
    h = 5.0

    # Initialize
    S_plus = np.zeros(len(data))
    S_minus = np.zeros(len(data))
    change_points = []

    for t in range(len(data)):
        x_t = data['z_vol'].iloc[t]

        if t == 0:
            S_plus[t] = max(0, x_t - k)
            S_minus[t] = min(0, x_t + k)
        else:
            S_plus[t] = max(0, S_plus[t-1] + x_t - k)
            S_minus[t] = min(0, S_minus[t-1] + x_t + k)

        # Check for change points
        if S_plus[t] > h:
            change_points.append(t)
            S_plus[t] = 0

        if S_minus[t] < -h:
            change_points.append(t)
            S_minus[t] = 0

    data['change_point'] = False
    data.loc[change_points, 'change_point'] = True

    return data, len(change_points)

# Process each company on its own timeline
google_vol, google_cp_count = compute_rolling_volatility_and_cusum(
    google_df, 'Google_return', 'Google'
)
microsoft_vol, microsoft_cp_count = compute_rolling_volatility_and_cusum(
    microsoft_df, 'Microsoft_return', 'Microsoft'
)
netflix_vol, netflix_cp_count = compute_rolling_volatility_and_cusum(
    netflix_df, 'Netflix_return', 'Netflix'
)

print(f"Google change points: {google_cp_count}")
print(f"Microsoft change points: {microsoft_cp_count}")
print(f"Netflix change points: {netflix_cp_count}")

print(f"\n➤ CUSUM Change Point Counts:")
print(f"   Google: {google_cp_count}")
print(f"   Microsoft: {microsoft_cp_count}")
print(f"   Netflix: {netflix_cp_count}")

# ============================================================================
# TASK 3: Pearson and Spearman Correlations
# ============================================================================

print("\n" + "="*80)
print("TASK 3: Correlations (Google vs Microsoft)")
print("="*80)

pearson_corr = aligned[['Google_return', 'Microsoft_return']].corr().iloc[0, 1]
spearman_corr = aligned[['Google_return', 'Microsoft_return']].corr(method='spearman').iloc[0, 1]

print(f"Pearson correlation: {pearson_corr:.4f}")
print(f"Spearman correlation: {spearman_corr:.4f}")

abs_pearson = abs(pearson_corr)
abs_spearman = abs(spearman_corr)

if abs_pearson > abs_spearman:
    larger_corr_type = "Pearson"
    larger_corr_value = pearson_corr
else:
    larger_corr_type = "Spearman"
    larger_corr_value = spearman_corr

print(f"\n➤ {larger_corr_type} correlation has larger absolute value")
print(f"➤ Coefficient: {larger_corr_value:.4f}")

# ============================================================================
# TASK 4: Granger Causality Test
# ============================================================================

print("\n" + "="*80)
print("TASK 4: Granger Causality Test (Microsoft → Netflix)")
print("="*80)

# Prepare data for Granger test
granger_data = aligned[['Microsoft_return', 'Netflix_return']].copy()

# Run Granger causality test with max lag 3
gc_result = grangercausalitytests(
    granger_data[['Netflix_return', 'Microsoft_return']],
    maxlag=3,
    verbose=False
)

# Extract p-value from ssr_ftest at lag 2
lag2_result = gc_result[2][0]
ssr_ftest_pvalue = lag2_result['ssr_ftest'][1]

print(f"Granger causality test (3 lags)")
print(f"P-value from ssr_ftest at lag 2: {ssr_ftest_pvalue:.4f}")

is_significant = ssr_ftest_pvalue < 0.05
print(f"Significant at 0.05 level: {'Yes' if is_significant else 'No'}")

print(f"\n➤ SSR F-test p-value (lag 2): {ssr_ftest_pvalue:.4f}")
print(f"➤ Significant at α=0.05: {'Yes' if is_significant else 'No'}")

# ============================================================================
# TASK 5: ARIMAX Model
# ============================================================================

print("\n" + "="*80)
print("TASK 5: ARIMAX Model for Google")
print("="*80)

# Prepare exogenous variables: Microsoft and Netflix returns at lags 1, 2, 3
arimax_data = aligned.copy()

for lag in [1, 2, 3]:
    arimax_data[f'MS_lag{lag}'] = arimax_data['Microsoft_return'].shift(lag)
    arimax_data[f'NF_lag{lag}'] = arimax_data['Netflix_return'].shift(lag)

# Drop rows with missing values after lagging
arimax_data = arimax_data.dropna().reset_index(drop=True)

# Dependent variable
y = arimax_data['Google_return']

# Exogenous variables
exog_cols = [f'MS_lag{i}' for i in [1, 2, 3]] + [f'NF_lag{i}' for i in [1, 2, 3]]
exog = arimax_data[exog_cols]

print(f"ARIMAX data after lagging: {len(arimax_data)} observations")
print(f"Exogenous variables: {exog_cols}")

# Fit SARIMAX model with order=(1,0,1), trend='c'
model = SARIMAX(
    y,
    exog=exog,
    order=(1, 0, 1),
    trend='c'
)
fitted_model = model.fit(disp=False)

# Compute in-sample R-squared
fitted_values = fitted_model.fittedvalues
residuals = y - fitted_values

SSE = np.sum(residuals**2)
SST = np.sum((y - y.mean())**2)
r_squared = 1 - (SSE / SST)

# Ljung-Box test on residuals at lag 10
lb_result = acorr_ljungbox(fitted_model.resid, lags=[10], return_df=True)
lb_pvalue = lb_result['lb_pvalue'].iloc[0]

print(f"In-sample R-squared: {r_squared:.4f}")
print(f"Ljung-Box p-value (lag 10): {lb_pvalue:.4f}")

print(f"\n➤ In-sample R²: {r_squared:.4f}")
print(f"➤ Ljung-Box p-value (lag 10): {lb_pvalue:.4f}")

# ============================================================================
# TASK 6: Visualization and Volatility Peak Analysis
# ============================================================================

print("\n" + "="*80)
print("TASK 6: Visualization and Volatility Peak Analysis")
print("="*80)

# Create figure
fig, ax = plt.subplots(figsize=(14, 7))

# Plot rolling volatility for all three companies
ax.plot(google_vol['Date'], google_vol['rolling_vol'],
        label='Google', linewidth=1.5, color='#4285F4')
ax.plot(microsoft_vol['Date'], microsoft_vol['rolling_vol'],
        label='Microsoft', linewidth=1.5, color='#7FBA00')
ax.plot(netflix_vol['Date'], netflix_vol['rolling_vol'],
        label='Netflix', linewidth=1.5, color='#E50914')

# Mark Google's CUSUM change points
google_change_points = google_vol[google_vol['change_point'] == True]
for idx, row in google_change_points.iterrows():
    ax.axvline(x=row['Date'], color='red', alpha=0.3, linewidth=0.8, linestyle='--')

# Compute monthly averages of Google's rolling volatility
google_vol['YearMonth'] = google_vol['Date'].dt.to_period('M')
monthly_avg = google_vol.groupby('YearMonth')['rolling_vol'].mean().reset_index()

# Find the month with highest average volatility (earliest if tie)
max_volatility = monthly_avg['rolling_vol'].max()
peak_month = monthly_avg[monthly_avg['rolling_vol'] == max_volatility].iloc[0]['YearMonth']

# Convert period to timestamp for plotting
peak_month_start = peak_month.to_timestamp()
peak_month_end = (peak_month + 1).to_timestamp()

# Highlight the peak month
ax.axvspan(peak_month_start, peak_month_end,
           alpha=0.2, color='yellow',
           label=f'Peak Month: {peak_month}')

# Labels and legend
ax.set_xlabel('Date', fontsize=12, fontweight='bold')
ax.set_ylabel('30-Day Rolling Volatility (Standard Deviation)', fontsize=12, fontweight='bold')
ax.set_title('30-Day Rolling Volatility for Google, Microsoft, and Netflix\nwith Google CUSUM Change Points',
             fontsize=14, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)

# Format x-axis
fig.autofmt_xdate()

# Save figure
plt.tight_layout()
plt.savefig('volatility_analysis.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'volatility_analysis.png'")

# Determine which company has the most change points
cp_counts = {
    'Google': google_cp_count,
    'Microsoft': microsoft_cp_count,
    'Netflix': netflix_cp_count
}
max_cp_company = max(cp_counts, key=cp_counts.get)

print(f"\nMonthly average volatility statistics for Google:")
print(f"Peak month: {peak_month} ({peak_month.strftime('%B %Y')})")
print(f"Peak volatility: {max_volatility:.6f}")

print(f"\n➤ Month/Year with highest average Google volatility: {peak_month.strftime('%B %Y')}")
print(f"➤ Company with largest number of CUSUM change points: {max_cp_company} ({cp_counts[max_cp_company]} points)")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("SUMMARY OF ALL RESULTS")
print("="*80)

print(f"\n1. Highest mean daily log return:")
print(f"   Company: {highest_company}")
print(f"   Mean: {highest_mean:.4f}")

print(f"\n2. CUSUM change point counts:")
print(f"   Google: {google_cp_count}")
print(f"   Microsoft: {microsoft_cp_count}")
print(f"   Netflix: {netflix_cp_count}")

print(f"\n3. Correlation (Google vs Microsoft):")
print(f"   Pearson: {pearson_corr:.4f}")
print(f"   Spearman: {spearman_corr:.4f}")
print(f"   Larger absolute value: {larger_corr_type} ({larger_corr_value:.4f})")

print(f"\n4. Granger causality (Microsoft → Netflix):")
print(f"   SSR F-test p-value (lag 2): {ssr_ftest_pvalue:.4f}")
print(f"   Significant at α=0.05: {'Yes' if is_significant else 'No'}")

print(f"\n5. ARIMAX model for Google:")
print(f"   In-sample R²: {r_squared:.4f}")
print(f"   Ljung-Box p-value (lag 10): {lb_pvalue:.4f}")

print(f"\n6. Volatility analysis:")
print(f"   Google peak volatility month: {peak_month.strftime('%B %Y')}")
print(f"   Company with most change points: {max_cp_company} ({cp_counts[max_cp_company]})")

print("\n" + "="*80)
print("Analysis complete!")
print("="*80)
