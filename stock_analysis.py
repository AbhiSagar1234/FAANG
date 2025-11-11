import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Step 1: Read and preprocess each CSV file
def preprocess_data(filename, company_name):
    """
    Read CSV, parse dates, filter data, compute log returns
    """
    df = pd.read_csv(filename)

    # Parse Date as timezone-aware datetime in UTC
    df['Date'] = pd.to_datetime(df['Date'], utc=True)

    # Keep only Date, Close, and Volume
    df = df[['Date', 'Close', 'Volume']].copy()

    # Convert Close and Volume to numeric
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')

    # Drop rows where Close or Volume are missing or non-positive
    df = df.dropna(subset=['Close', 'Volume'])
    df = df[(df['Close'] > 0) & (df['Volume'] > 0)]

    # Remove duplicate dates by keeping the last occurrence
    df = df.drop_duplicates(subset='Date', keep='last')

    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)

    # Compute daily log returns: ln(Close_t / Close_t-1)
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))

    # Drop the first missing return
    df = df.dropna(subset=['log_return'])

    return df

# Load and preprocess each company's data
print("Loading and preprocessing data...")
google_df = preprocess_data('Google.csv', 'Google')
microsoft_df = preprocess_data('Microsoft.csv', 'Microsoft')
netflix_df = preprocess_data('Netflix.csv', 'Netflix')

print(f"Google: {len(google_df)} rows")
print(f"Microsoft: {len(microsoft_df)} rows")
print(f"Netflix: {len(netflix_df)} rows")

# Step 2: Inner join the three return series on Date
print("\nAligning return series...")
aligned = google_df[['Date', 'log_return']].rename(columns={'log_return': 'Google'})
aligned = aligned.merge(
    microsoft_df[['Date', 'log_return']].rename(columns={'log_return': 'Microsoft'}),
    on='Date', how='inner'
)
aligned = aligned.merge(
    netflix_df[['Date', 'log_return']].rename(columns={'log_return': 'Netflix'}),
    on='Date', how='inner'
)
aligned = aligned.sort_values('Date').reset_index(drop=True)

print(f"Aligned data: {len(aligned)} rows")

# Step 3: Compute mean daily log return for each company
print("\n" + "="*60)
print("TASK 1: Mean Daily Log Returns")
print("="*60)
mean_google = aligned['Google'].mean()
mean_microsoft = aligned['Microsoft'].mean()
mean_netflix = aligned['Netflix'].mean()

print(f"Google mean daily log return: {mean_google:.4f}")
print(f"Microsoft mean daily log return: {mean_microsoft:.4f}")
print(f"Netflix mean daily log return: {mean_netflix:.4f}")

means = {'Google': mean_google, 'Microsoft': mean_microsoft, 'Netflix': mean_netflix}
highest_company = max(means, key=means.get)
highest_mean = means[highest_company]

print(f"\nHighest mean daily log return: {highest_company} with {highest_mean:.4f}")

# Step 4: Compute 30-day rolling volatility and apply CUSUM
def compute_cusum_changepoints(series, k=0.5, h=5.0):
    """
    Apply two-sided CUSUM algorithm
    """
    n = len(series)
    S_plus = np.zeros(n)
    S_minus = np.zeros(n)
    changepoints = []

    for t in range(1, n):
        # S_plus
        S_plus[t] = max(0, S_plus[t-1] + series.iloc[t] - k)
        if S_plus[t] > h:
            changepoints.append(t)
            S_plus[t] = 0

        # S_minus
        S_minus[t] = min(0, S_minus[t-1] + series.iloc[t] + k)
        if S_minus[t] < -h:
            changepoints.append(t)
            S_minus[t] = 0

    return changepoints

def process_volatility_cusum(df, company_name):
    """
    Compute 30-day rolling volatility, standardize, and apply CUSUM
    """
    # Compute 30-day rolling volatility
    df['rolling_vol'] = df['log_return'].rolling(window=30, min_periods=30).std(ddof=0)

    # Drop NaN values from rolling window
    vol_series = df['rolling_vol'].dropna()

    # Standardize using z-scores
    mean_vol = vol_series.mean()
    std_vol = vol_series.std(ddof=1)  # Use sample std for z-score
    z_scores = (vol_series - mean_vol) / std_vol

    # Apply CUSUM
    changepoints = compute_cusum_changepoints(z_scores, k=0.5, h=5.0)

    return df, changepoints, z_scores

print("\n" + "="*60)
print("TASK 2: 30-day Rolling Volatility and CUSUM Change Points")
print("="*60)

google_vol, google_changepoints, google_z = process_volatility_cusum(google_df.copy(), 'Google')
microsoft_vol, microsoft_changepoints, microsoft_z = process_volatility_cusum(microsoft_df.copy(), 'Microsoft')
netflix_vol, netflix_changepoints, netflix_z = process_volatility_cusum(netflix_df.copy(), 'Netflix')

print(f"Google CUSUM change points detected: {len(google_changepoints)}")
print(f"Microsoft CUSUM change points detected: {len(microsoft_changepoints)}")
print(f"Netflix CUSUM change points detected: {len(netflix_changepoints)}")

# Step 5: Compute correlations between Google and Microsoft
print("\n" + "="*60)
print("TASK 3: Correlation Analysis (Google vs Microsoft)")
print("="*60)

pearson_corr = aligned['Google'].corr(aligned['Microsoft'], method='pearson')
spearman_corr = aligned['Google'].corr(aligned['Microsoft'], method='spearman')

print(f"Pearson correlation: {pearson_corr:.4f}")
print(f"Spearman correlation: {spearman_corr:.4f}")

abs_pearson = abs(pearson_corr)
abs_spearman = abs(spearman_corr)

if abs_pearson > abs_spearman:
    print(f"\nLarger absolute value: Pearson with {pearson_corr:.4f}")
else:
    print(f"\nLarger absolute value: Spearman with {spearman_corr:.4f}")

# Step 6: Two-sample t-test (Microsoft vs Netflix)
print("\n" + "="*60)
print("TASK 4: Two-Sample T-Test (Microsoft vs Netflix)")
print("="*60)

# Verify same number of observations
print(f"Microsoft sample size: {len(aligned['Microsoft'])}")
print(f"Netflix sample size: {len(aligned['Netflix'])}")

# Perform two-sided t-test with unequal variances (Welch's t-test)
t_stat, p_value = stats.ttest_ind(aligned['Microsoft'], aligned['Netflix'], equal_var=False)

print(f"\nT-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")
print(f"P-value < 0.05: {p_value < 0.05}")

# Step 7: Create volatility plot with CUSUM markers
print("\n" + "="*60)
print("TASK 5: Volatility Plot and Monthly Analysis")
print("="*60)

# Prepare data for plotting
google_vol_clean = google_vol[['Date', 'rolling_vol']].dropna()
microsoft_vol_clean = microsoft_vol[['Date', 'rolling_vol']].dropna()
netflix_vol_clean = netflix_vol[['Date', 'rolling_vol']].dropna()

# Create plot
plt.figure(figsize=(14, 8))
plt.plot(google_vol_clean['Date'], google_vol_clean['rolling_vol'],
         label='Google', linewidth=1.5, alpha=0.8)
plt.plot(microsoft_vol_clean['Date'], microsoft_vol_clean['rolling_vol'],
         label='Microsoft', linewidth=1.5, alpha=0.8)
plt.plot(netflix_vol_clean['Date'], netflix_vol_clean['rolling_vol'],
         label='Netflix', linewidth=1.5, alpha=0.8)

# Mark Google's CUSUM change points
google_dates_with_vol = google_vol[google_vol['rolling_vol'].notna()].reset_index(drop=True)
for cp in google_changepoints:
    if cp < len(google_dates_with_vol):
        cp_date = google_dates_with_vol.loc[cp, 'Date']
        plt.axvline(x=cp_date, color='red', linestyle='--', alpha=0.3, linewidth=0.8)

# Compute monthly averages of Google's rolling volatility
google_vol_monthly = google_vol_clean.copy()
google_vol_monthly['YearMonth'] = google_vol_monthly['Date'].dt.to_period('M')
monthly_avg = google_vol_monthly.groupby('YearMonth')['rolling_vol'].mean()

# Find month with highest average volatility
max_month = monthly_avg.idxmax()
max_volatility = monthly_avg.max()

print(f"Month with highest average volatility: {max_month} (volatility: {max_volatility:.6f})")

# Highlight the month on the plot
month_start = max_month.to_timestamp()
month_end = (max_month + 1).to_timestamp()
plt.axvspan(month_start, month_end, alpha=0.2, color='yellow',
            label=f'Peak Month: {max_month}')

plt.xlabel('Date', fontsize=12)
plt.ylabel('30-Day Rolling Volatility', fontsize=12)
plt.title('30-Day Rolling Volatility for Google, Microsoft, and Netflix\nwith Google CUSUM Change Points',
          fontsize=14)
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('volatility_plot.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'volatility_plot.png'")

# Step 8: Final insight - Company with largest number of change points
print("\n" + "="*60)
print("TASK 6: Final Insight - Largest Number of Change Points")
print("="*60)

changepoint_counts = {
    'Netflix': len(netflix_changepoints),
    'Microsoft': len(microsoft_changepoints),
    'Google': len(google_changepoints)
}

print(f"Netflix: {changepoint_counts['Netflix']} change points")
print(f"Microsoft: {changepoint_counts['Microsoft']} change points")
print(f"Google: {changepoint_counts['Google']} change points")

max_cp_company = max(changepoint_counts, key=changepoint_counts.get)
print(f"\nCompany with largest number of change points: {max_cp_company}")

# Encode result: 1=Netflix, 2=Microsoft, 3=Google
code_mapping = {'Netflix': 1, 'Microsoft': 2, 'Google': 3}
result_code = code_mapping[max_cp_company]

print(f"\n" + "="*60)
print("FINAL RESULT CODE")
print("="*60)
print(f"Numeric code: {result_code}")
print(f"(1=Netflix, 2=Microsoft, 3=Google)")
