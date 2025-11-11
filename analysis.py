#!/usr/bin/env python3
"""
Econometric and Geometric Analysis of Technology Stocks
Analyzing Netflix, Microsoft, and Google using deterministic methods
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestNeighbors
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("ECONOMETRIC ANALYSIS OF TECHNOLOGY STOCKS")
print("=" * 80)
print()

# ============================================================================
# STEP 1: LOAD AND CLEAN DATA
# ============================================================================
print("STEP 1: Loading and cleaning data...")
print("-" * 80)

# Load datasets
netflix = pd.read_csv('Netflix.csv')
microsoft = pd.read_csv('Microsoft.csv')
google = pd.read_csv('Google.csv')

# Convert Date to timezone-naive datetime
netflix['Date'] = pd.to_datetime(netflix['Date']).dt.tz_localize(None)
microsoft['Date'] = pd.to_datetime(microsoft['Date']).dt.tz_localize(None)
google['Date'] = pd.to_datetime(google['Date']).dt.tz_localize(None)

# Convert numeric columns
numeric_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
for col in numeric_cols:
    netflix[col] = pd.to_numeric(netflix[col], errors='coerce')
    microsoft[col] = pd.to_numeric(microsoft[col], errors='coerce')
    google[col] = pd.to_numeric(google[col], errors='coerce')

# Remove rows with missing values
netflix = netflix.dropna()
microsoft = microsoft.dropna()
google = google.dropna()

print(f"Netflix records: {len(netflix)}")
print(f"Microsoft records: {len(microsoft)}")
print(f"Google records: {len(google)}")
print()

# ============================================================================
# STEP 2: MERGE ON COMMON TRADING DAYS
# ============================================================================
print("STEP 2: Merging datasets on common trading days...")
print("-" * 80)

# Merge on common dates only
merged = netflix[['Date', 'Close']].merge(
    microsoft[['Date', 'Close']], on='Date', suffixes=('_Netflix', '_Microsoft')
)
merged = merged.merge(
    google[['Date', 'Close']], on='Date'
)
merged.rename(columns={'Close': 'Close_Google'}, inplace=True)

# Sort by Date and set as index
merged = merged.sort_values('Date').reset_index(drop=True)
merged.set_index('Date', inplace=True)

print(f"Common trading days: {len(merged)}")
print(f"Date range: {merged.index[0]} to {merged.index[-1]}")
print()

# ============================================================================
# STEP 3: DESCRIPTIVE STATISTICS
# ============================================================================
print("STEP 3: Descriptive Statistics of Daily Close Prices")
print("=" * 80)
print()

netflix_mean = merged['Close_Netflix'].mean()
netflix_std = merged['Close_Netflix'].std()
microsoft_mean = merged['Close_Microsoft'].mean()
microsoft_std = merged['Close_Microsoft'].std()
google_mean = merged['Close_Google'].mean()
google_std = merged['Close_Google'].std()

print(f"Netflix:")
print(f"  Mean: ${netflix_mean:.4f}")
print(f"  Standard Deviation: ${netflix_std:.4f}")
print()
print(f"Microsoft:")
print(f"  Mean: ${microsoft_mean:.4f}")
print(f"  Standard Deviation: ${microsoft_std:.4f}")
print()
print(f"Google:")
print(f"  Mean: ${google_mean:.4f}")
print(f"  Standard Deviation: ${google_std:.4f}")
print()

# ============================================================================
# STEP 4: ONE-WAY ANOVA
# ============================================================================
print("STEP 4: One-Way ANOVA on Close Prices")
print("=" * 80)
print()

# Prepare data for ANOVA
netflix_prices = merged['Close_Netflix'].values
microsoft_prices = merged['Close_Microsoft'].values
google_prices = merged['Close_Google'].values

# Perform one-way ANOVA
f_statistic, p_value = stats.f_oneway(netflix_prices, microsoft_prices, google_prices)

print(f"F-statistic: {f_statistic:.4f}")
print(f"p-value: {p_value:.4e}")
print()
if p_value < 0.05:
    print("Conclusion: The companies exhibit statistically distinct average closing prices (p < 0.05)")
else:
    print("Conclusion: No significant difference in average closing prices (p >= 0.05)")
print()

# ============================================================================
# STEP 5: REGRESSION DISCONTINUITY DESIGN (RDD)
# ============================================================================
print("STEP 5: Regression Discontinuity Design around 2020-03-16")
print("=" * 80)
print()

# Create a dataset with Date as a column for Netflix
netflix_rdd = netflix[['Date', 'Close']].copy()
netflix_rdd = netflix_rdd.sort_values('Date').reset_index(drop=True)

# Define cutoff date
cutoff_date = pd.Timestamp('2020-03-16')

# Calculate trading days relative to cutoff
netflix_rdd['days_from_cutoff'] = 0
cutoff_idx = None

# Find the cutoff index
for idx, date in enumerate(netflix_rdd['Date']):
    if date == cutoff_date:
        cutoff_idx = idx
        break

if cutoff_idx is None:
    # Find the closest trading day to cutoff
    netflix_rdd['date_diff'] = abs(netflix_rdd['Date'] - cutoff_date)
    cutoff_idx = netflix_rdd['date_diff'].idxmin()
    print(f"Note: 2020-03-16 is not a trading day. Using closest trading day: {netflix_rdd.loc[cutoff_idx, 'Date']}")
    print()

# Calculate x (trading days relative to cutoff)
for idx in range(len(netflix_rdd)):
    netflix_rdd.loc[idx, 'days_from_cutoff'] = idx - cutoff_idx

# Create post indicator
netflix_rdd['post'] = (netflix_rdd['days_from_cutoff'] >= 0).astype(int)

# Filter to ±20 trading days
rdd_window = netflix_rdd[
    (netflix_rdd['days_from_cutoff'] >= -20) &
    (netflix_rdd['days_from_cutoff'] <= 20)
].copy()

print(f"RDD window: {len(rdd_window)} trading days")
print(f"Date range: {rdd_window['Date'].min()} to {rdd_window['Date'].max()}")
print()

# Prepare regression variables
X_rdd = rdd_window[['post', 'days_from_cutoff']].copy()
X_rdd['post_x_days'] = X_rdd['post'] * X_rdd['days_from_cutoff']
X_rdd = sm.add_constant(X_rdd)
y_rdd = rdd_window['Close']

# Fit OLS regression
rdd_model = sm.OLS(y_rdd, X_rdd).fit()

# Extract results
post_coef = rdd_model.params['post']
post_se = rdd_model.bse['post']
post_pvalue = rdd_model.pvalues['post']

print("RDD Regression Results:")
print(f"  Coefficient on 'post': {post_coef:.4f}")
print(f"  Standard error: {post_se:.4f}")
print(f"  p-value: {post_pvalue:.4f}")
print()
if post_pvalue < 0.05:
    print(f"Conclusion: Significant discontinuity at 2020-03-16 (p < 0.05)")
    if post_coef > 0:
        print(f"  Netflix price increased by approximately ${post_coef:.2f} after the cutoff")
    else:
        print(f"  Netflix price decreased by approximately ${abs(post_coef):.2f} after the cutoff")
else:
    print("Conclusion: No significant discontinuity detected (p >= 0.05)")
print()

# ============================================================================
# STEP 6: NONLINEAR DEPENDENCY ANALYSIS WITH ISOMAP
# ============================================================================
print("STEP 6: Nonlinear Dependency Analysis using Isomap")
print("=" * 80)
print()

# Compute daily percentage returns (multiplied by 100)
returns_df = pd.DataFrame()
returns_df['Netflix_Return'] = merged['Close_Netflix'].pct_change() * 100
returns_df['Microsoft_Return'] = merged['Close_Microsoft'].pct_change() * 100
returns_df['Google_Return'] = merged['Close_Google'].pct_change() * 100

# Remove first row (NaN)
returns_df = returns_df.dropna()

print(f"Returns computed: {len(returns_df)} trading days")
print()

# Standardize returns (z-scores)
returns_standardized = pd.DataFrame()
returns_standardized['Netflix_Return'] = (returns_df['Netflix_Return'] - returns_df['Netflix_Return'].mean()) / returns_df['Netflix_Return'].std()
returns_standardized['Microsoft_Return'] = (returns_df['Microsoft_Return'] - returns_df['Microsoft_Return'].mean()) / returns_df['Microsoft_Return'].std()
returns_standardized['Google_Return'] = (returns_df['Google_Return'] - returns_df['Google_Return'].mean()) / returns_df['Google_Return'].std()

# Apply Isomap
print("Applying Isomap with 5 nearest neighbors and 2 components...")
isomap = Isomap(n_neighbors=5, n_components=2)
embedding = isomap.fit_transform(returns_standardized)

print("Isomap embedding complete.")
print()

# ============================================================================
# STEP 7: ISOMAP METRICS
# ============================================================================
print("STEP 7: Isomap Embedding Metrics")
print("=" * 80)
print()

# Mean of components
component1_mean = embedding[:, 0].mean()
component2_mean = embedding[:, 1].mean()

print(f"Mean of Component 1: {component1_mean:.6f}")
print(f"Mean of Component 2: {component2_mean:.6f}")
print()

# Average nearest-neighbor distance
# For each point, find its closest other point
nn = NearestNeighbors(n_neighbors=2)  # 2 because first neighbor is itself
nn.fit(embedding)
distances, indices = nn.kneighbors(embedding)
# distances[:, 1] gives distance to closest other point
avg_nn_distance = distances[:, 1].mean()

print(f"Average Nearest-Neighbor Distance: {avg_nn_distance:.6f}")
print()

# ============================================================================
# STEP 8: VISUALIZATION
# ============================================================================
print("STEP 8: Creating Isomap Embedding Visualization")
print("=" * 80)
print()

plt.figure(figsize=(12, 8))
scatter = plt.scatter(
    embedding[:, 0],
    embedding[:, 1],
    c=returns_standardized['Netflix_Return'].values,
    cmap='RdYlBu_r',
    alpha=0.6,
    s=20
)
plt.colorbar(scatter, label='Standardized Netflix Return')
plt.xlabel('Isomap Component 1', fontsize=12)
plt.ylabel('Isomap Component 2', fontsize=12)
plt.title('Two-Dimensional Isomap Embedding of Technology Stock Returns', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('isomap_embedding.png', dpi=300, bbox_inches='tight')
print("Visualization saved as: isomap_embedding.png")
print()

# ============================================================================
# STEP 9: DENSITY ANALYSIS AND CLUSTER CONCENTRATION
# ============================================================================
print("STEP 9: Density Analysis and Cluster Concentration")
print("=" * 80)
print()

# Compute density scores using 5th-nearest neighbor
nn_5 = NearestNeighbors(n_neighbors=6)  # 6 because first neighbor is itself
nn_5.fit(embedding)
distances_5, indices_5 = nn_5.kneighbors(embedding)
# distances_5[:, 5] gives distance to 5th-nearest neighbor
fifth_nn_distances = distances_5[:, 5]

# Density score = 1 / distance to 5th-nearest neighbor
density_scores = 1.0 / fifth_nn_distances

print(f"Density scores computed for {len(density_scores)} points")
print()

# Rank by density and select top 10%
n_top = int(0.10 * len(density_scores))
top_indices = np.argsort(density_scores)[-n_top:]

mean_density_top = density_scores[top_indices].mean()
mean_density_all = density_scores.mean()

concentration_ratio = mean_density_top / mean_density_all

print(f"Number of points in top 10%: {n_top}")
print(f"Mean density score (top 10%): {mean_density_top:.6f}")
print(f"Mean density score (all points): {mean_density_all:.6f}")
print(f"Cluster Concentration Ratio: {concentration_ratio:.4f}")
print()

print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print()

# ============================================================================
# SUMMARY OF KEY RESULTS
# ============================================================================
print("SUMMARY OF KEY RESULTS")
print("=" * 80)
print()
print("1. DESCRIPTIVE STATISTICS:")
print(f"   Netflix - Mean: ${netflix_mean:.4f}, SD: ${netflix_std:.4f}")
print(f"   Microsoft - Mean: ${microsoft_mean:.4f}, SD: ${microsoft_std:.4f}")
print(f"   Google - Mean: ${google_mean:.4f}, SD: ${google_std:.4f}")
print()
print("2. ONE-WAY ANOVA:")
print(f"   F-statistic: {f_statistic:.4f}")
print(f"   p-value: {p_value:.4e}")
print()
print("3. REGRESSION DISCONTINUITY DESIGN (2020-03-16):")
print(f"   Coefficient on 'post': {post_coef:.4f}")
print(f"   Standard error: {post_se:.4f}")
print(f"   p-value: {post_pvalue:.4f}")
print()
print("4. ISOMAP EMBEDDING METRICS:")
print(f"   Mean of Component 1: {component1_mean:.6f}")
print(f"   Mean of Component 2: {component2_mean:.6f}")
print(f"   Average Nearest-Neighbor Distance: {avg_nn_distance:.6f}")
print()
print("5. CLUSTER CONCENTRATION:")
print(f"   Concentration Ratio: {concentration_ratio:.4f}")
print()
print("=" * 80)
