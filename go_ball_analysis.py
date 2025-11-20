# =============================================================================
# GO BALL ANALYSIS - 2026 NFL Big Data Bowl
# =============================================================================
# Analysis of deep vertical "go" routes: what makes them successful,
# how defenders recover, and predicting completion probability.
#
# Run this script on Kaggle to generate all figures and CSV exports.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from glob import glob
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

# =============================================================================
# CONFIGURATION
# =============================================================================

# Kaggle paths
BASE_PATH = '/kaggle/input/nfl-big-data-bowl-2026-analytics/114239_nfl_competition_files_published_analytics_final/'
INPUT_PATH = f'{BASE_PATH}train/'
OUTPUT_DIR = '/kaggle/working/'

# Create output directories
import os
os.makedirs(f'{OUTPUT_DIR}figures', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}results', exist_ok=True)

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================

print("=" * 80)
print("STEP 1: LOADING DATA")
print("=" * 80)

# Load supplementary data
supplementary = pd.read_csv(f'{BASE_PATH}supplementary_data.csv')
print(f"Loaded supplementary data: {len(supplementary)} plays")

# Print columns to debug
print(f"\nSupplementary columns: {list(supplementary.columns)}")

# Filter to GO routes only (completions and incompletions, no penalties)
go_plays = supplementary[
    (supplementary['route_of_targeted_receiver'] == 'GO') &
    (supplementary['pass_result'].isin(['C', 'I'])) &
    (supplementary['play_nullified_by_penalty'] == 'N')
].copy()

print(f"GO routes (C/I, no penalties): {len(go_plays)} plays")
print(f"  Completions: {(go_plays['pass_result'] == 'C').sum()}")
print(f"  Incompletions: {(go_plays['pass_result'] == 'I').sum()}")

# Get unique game_id/play_id combinations for GO routes
go_play_keys = set(zip(go_plays['game_id'], go_plays['play_id']))

# Load tracking data for all weeks
print("\nLoading tracking data...")

input_dfs = []
output_dfs = []

for week in range(1, 19):
    # Input data (before throw)
    input_file = f'{INPUT_PATH}input_2023_w{week:02d}.csv'
    if os.path.exists(input_file):
        df = pd.read_csv(input_file)
        # Filter to GO routes only
        df = df[df.apply(lambda x: (x['game_id'], x['play_id']) in go_play_keys, axis=1)]
        input_dfs.append(df)
        print(f"  Week {week}: {len(df)} input frames")

    # Output data (after throw)
    output_file = f'{INPUT_PATH}output_2023_w{week:02d}.csv'
    if os.path.exists(output_file):
        df = pd.read_csv(output_file)
        # Filter to GO routes only
        df = df[df.apply(lambda x: (x['game_id'], x['play_id']) in go_play_keys, axis=1)]
        output_dfs.append(df)
        print(f"  Week {week}: {len(df)} output frames")

input_data = pd.concat(input_dfs, ignore_index=True)
output_data = pd.concat(output_dfs, ignore_index=True)

print(f"\nTotal input frames: {len(input_data)}")
print(f"Total output frames: {len(output_data)}")

# =============================================================================
# STEP 2: STANDARDIZE FIELD DIRECTION
# =============================================================================

print("\n" + "=" * 80)
print("STEP 2: STANDARDIZING FIELD DIRECTION")
print("=" * 80)

def standardize_coordinates(df):
    """
    Standardize so all plays move left to right (increasing x).
    If play_direction == 'left', flip the coordinates.
    """
    df = df.copy()

    # Get play direction for each play
    play_directions = df.groupby(['game_id', 'play_id'])['play_direction'].first()

    # Create mask for plays going left
    left_plays = df.apply(
        lambda x: play_directions.get((x['game_id'], x['play_id']), 'right') == 'left',
        axis=1
    )

    # Flip coordinates for left-going plays
    df.loc[left_plays, 'x'] = 120 - df.loc[left_plays, 'x']
    df.loc[left_plays, 'y'] = 53.3 - df.loc[left_plays, 'y']

    # Flip direction angles if they exist
    if 'dir' in df.columns:
        df.loc[left_plays, 'dir'] = (180 - df.loc[left_plays, 'dir']) % 360
    if 'o' in df.columns:
        df.loc[left_plays, 'o'] = (180 - df.loc[left_plays, 'o']) % 360

    return df

# For input data, we need play_direction
# Merge play_direction from supplementary if not present
if 'play_direction' not in input_data.columns:
    input_data = input_data.merge(
        go_plays[['game_id', 'play_id']].drop_duplicates(),
        on=['game_id', 'play_id'],
        how='inner'
    )
    # Get play_direction from the first row of each play in input
    play_dir_map = input_data.groupby(['game_id', 'play_id']).apply(
        lambda x: x['play_direction'].iloc[0] if 'play_direction' in x.columns else 'right'
    ).to_dict()

input_data = standardize_coordinates(input_data)

# For output data, we need to get play_direction from input
output_data = output_data.merge(
    input_data[['game_id', 'play_id', 'play_direction']].drop_duplicates(),
    on=['game_id', 'play_id'],
    how='left'
)
output_data = standardize_coordinates(output_data)

print("Field direction standardized (all plays now go left → right)")

# =============================================================================
# STEP 3: CALCULATE METRICS FOR EACH PLAY
# =============================================================================

print("\n" + "=" * 80)
print("STEP 3: CALCULATING METRICS")
print("=" * 80)

def calculate_play_metrics(game_id, play_id, input_df, output_df, supp_row):
    """
    Calculate all metrics for a single GO route play.

    Nearest defender = whoever is closest at pass arrival (Option A)
    Then track that same defender back to throw.
    """

    # Get input data for this play (before throw)
    play_input = input_df[(input_df['game_id'] == game_id) &
                          (input_df['play_id'] == play_id)]

    # Get output data for this play (after throw)
    play_output = output_df[(output_df['game_id'] == game_id) &
                            (output_df['play_id'] == play_id)]

    if len(play_input) == 0 or len(play_output) == 0:
        return None

    # Get targeted receiver
    receiver_input = play_input[play_input['player_role'] == 'Targeted Receiver']
    if len(receiver_input) == 0:
        return None

    receiver_nfl_id = receiver_input['nfl_id'].iloc[0]

    # Get absolute yardline from input data (first frame)
    first_input_frame = play_input.iloc[0]
    absolute_yardline = first_input_frame.get('absolute_yardline_number', None)

    # Get receiver data at throw (last input frame) and arrival (last output frame)
    receiver_at_throw = receiver_input[
        receiver_input['frame_id'] == receiver_input['frame_id'].max()
    ].iloc[0]

    receiver_output = play_output[play_output['nfl_id'] == receiver_nfl_id]
    if len(receiver_output) == 0:
        return None

    receiver_at_arrival = receiver_output[
        receiver_output['frame_id'] == receiver_output['frame_id'].max()
    ].iloc[0]

    # Get all defenders at arrival
    defenders_at_arrival = play_output[
        (play_output['frame_id'] == play_output['frame_id'].max()) &
        (play_output['nfl_id'] != receiver_nfl_id)
    ]

    # We need to identify defenders - they're in output but not the receiver
    # Get defender nfl_ids from input data
    defender_ids = play_input[play_input['player_side'] == 'Defense']['nfl_id'].unique()

    defenders_at_arrival = play_output[
        (play_output['frame_id'] == play_output['frame_id'].max()) &
        (play_output['nfl_id'].isin(defender_ids))
    ]

    if len(defenders_at_arrival) == 0:
        return None

    # Find nearest defender at arrival
    distances_at_arrival = np.sqrt(
        (defenders_at_arrival['x'] - receiver_at_arrival['x'])**2 +
        (defenders_at_arrival['y'] - receiver_at_arrival['y'])**2
    )

    nearest_defender_idx = distances_at_arrival.idxmin()
    nearest_defender_id = defenders_at_arrival.loc[nearest_defender_idx, 'nfl_id']
    separation_at_arrival = distances_at_arrival.min()

    # Find that same defender at throw
    defender_at_throw = play_input[
        (play_input['nfl_id'] == nearest_defender_id) &
        (play_input['frame_id'] == play_input['frame_id'].max())
    ]

    if len(defender_at_throw) == 0:
        return None

    defender_at_throw = defender_at_throw.iloc[0]

    separation_at_throw = np.sqrt(
        (defender_at_throw['x'] - receiver_at_throw['x'])**2 +
        (defender_at_throw['y'] - receiver_at_throw['y'])**2
    )

    # Calculate time in air (number of output frames * 0.1 seconds)
    num_output_frames = play_output['frame_id'].max()
    time_in_air = num_output_frames * 0.1  # Assuming 10 fps

    # Closing speed (positive = defender closed gap)
    closing_speed = (separation_at_throw - separation_at_arrival) / time_in_air if time_in_air > 0 else 0

    # Receiver speed metrics
    max_speed = receiver_input['s'].max()
    speed_at_throw = receiver_at_throw['s']

    # Acceleration metrics
    max_acceleration = receiver_input['a'].max()

    # Path deviation: how far receiver moved from straight-line path
    # Calculate expected position if running straight
    first_frame = receiver_input[receiver_input['frame_id'] == receiver_input['frame_id'].min()].iloc[0]

    # Direction at start
    start_x, start_y = first_frame['x'], first_frame['y']
    end_x, end_y = receiver_at_arrival['x'], receiver_at_arrival['y']

    # Calculate lateral deviation (y-axis movement)
    lateral_deviation = abs(end_y - start_y)

    # Total distance traveled vs straight-line distance
    straight_line_dist = np.sqrt((end_x - start_x)**2 + (end_y - start_y)**2)

    # Ball landing position
    ball_land_x = receiver_at_throw.get('ball_land_x', end_x)
    ball_land_y = receiver_at_throw.get('ball_land_y', end_y)

    # Air yards (depth of throw)
    air_yards = supp_row['pass_length'] if pd.notna(supp_row['pass_length']) else (end_x - start_x)

    return {
        'game_id': game_id,
        'play_id': play_id,
        'receiver_nfl_id': receiver_nfl_id,
        'nearest_defender_id': nearest_defender_id,
        'pass_result': supp_row['pass_result'],
        'is_complete': 1 if supp_row['pass_result'] == 'C' else 0,

        # Separation metrics
        'separation_at_throw': separation_at_throw,
        'separation_at_arrival': separation_at_arrival,
        'separation_change': separation_at_throw - separation_at_arrival,
        'closing_speed': closing_speed,

        # Speed metrics
        'max_speed': max_speed,
        'speed_at_throw': speed_at_throw,
        'max_acceleration': max_acceleration,

        # Route metrics
        'lateral_deviation': lateral_deviation,
        'air_yards': air_yards,
        'time_in_air': time_in_air,

        # Field position
        'start_x': start_x,
        'start_y': start_y,
        'end_x': end_x,
        'end_y': end_y,
        'ball_land_x': ball_land_x,
        'ball_land_y': ball_land_y,
        'absolute_yardline': absolute_yardline,

        # Play context
        'down': supp_row['down'],
        'yards_to_go': supp_row['yards_to_go'],
        'quarter': supp_row['quarter'],
        'coverage_type': supp_row['team_coverage_type'],
        'man_zone': supp_row['team_coverage_man_zone'],
        'defenders_in_box': supp_row['defenders_in_the_box'],
        'play_action': supp_row['play_action'],

        # Outcome metrics
        'epa': supp_row['expected_points_added'],
        'yards_gained': supp_row['yards_gained']
    }

# Calculate metrics for all GO route plays
print("Calculating metrics for each play...")

metrics_list = []
for idx, row in go_plays.iterrows():
    game_id = row['game_id']
    play_id = row['play_id']

    metrics = calculate_play_metrics(game_id, play_id, input_data, output_data, row)
    if metrics:
        metrics_list.append(metrics)

    if len(metrics_list) % 100 == 0:
        print(f"  Processed {len(metrics_list)} plays...")

metrics_df = pd.DataFrame(metrics_list)
print(f"\nSuccessfully calculated metrics for {len(metrics_df)} plays")

# Save metrics
metrics_df.to_csv(f'{OUTPUT_DIR}results/go_route_metrics.csv', index=False)
print(f"Saved: results/go_route_metrics.csv")

# =============================================================================
# STEP 4: SUMMARY STATISTICS
# =============================================================================

print("\n" + "=" * 80)
print("STEP 4: SUMMARY STATISTICS")
print("=" * 80)

# Compare completions vs incompletions
summary_stats = metrics_df.groupby('pass_result').agg({
    'separation_at_throw': ['mean', 'std'],
    'separation_at_arrival': ['mean', 'std'],
    'closing_speed': ['mean', 'std'],
    'max_speed': ['mean', 'std'],
    'air_yards': ['mean', 'std'],
    'epa': ['mean', 'std']
}).round(2)

print("\nComparison: Completions vs Incompletions")
print(summary_stats)

# Flatten column names for export
summary_stats.columns = ['_'.join(col).strip() for col in summary_stats.columns.values]
summary_stats.to_csv(f'{OUTPUT_DIR}results/summary_stats.csv')
print(f"\nSaved: results/summary_stats.csv")

# =============================================================================
# QUESTION 1: What Makes a GO Route Successful?
# =============================================================================

print("\n" + "=" * 80)
print("QUESTION 1: WHAT MAKES A GO ROUTE SUCCESSFUL?")
print("=" * 80)

# Key metrics comparison
key_metrics = ['separation_at_throw', 'separation_at_arrival', 'closing_speed',
               'max_speed', 'lateral_deviation', 'air_yards']

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, metric in enumerate(key_metrics):
    ax = axes[i]

    completions = metrics_df[metrics_df['is_complete'] == 1][metric]
    incompletions = metrics_df[metrics_df['is_complete'] == 0][metric]

    ax.boxplot([completions.dropna(), incompletions.dropna()],
               labels=['Complete', 'Incomplete'])
    ax.set_title(metric.replace('_', ' ').title())
    ax.set_ylabel(metric)

plt.suptitle('GO Route Success Factors: Completions vs Incompletions', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}figures/q1_success_factors.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q1_success_factors.png")

# Statistical significance
from scipy import stats

print("\nT-test Results (Completions vs Incompletions):")
significance_results = []
for metric in key_metrics:
    comp = metrics_df[metrics_df['is_complete'] == 1][metric].dropna()
    incomp = metrics_df[metrics_df['is_complete'] == 0][metric].dropna()

    t_stat, p_value = stats.ttest_ind(comp, incomp)

    result = {
        'metric': metric,
        'complete_mean': comp.mean(),
        'incomplete_mean': incomp.mean(),
        'difference': comp.mean() - incomp.mean(),
        't_statistic': t_stat,
        'p_value': p_value,
        'significant': 'Yes' if p_value < 0.05 else 'No'
    }
    significance_results.append(result)

    print(f"  {metric}: diff={result['difference']:.2f}, p={p_value:.4f} {'***' if p_value < 0.01 else '**' if p_value < 0.05 else ''}")

sig_df = pd.DataFrame(significance_results)
sig_df.to_csv(f'{OUTPUT_DIR}results/q1_statistical_tests.csv', index=False)
print(f"\nSaved: results/q1_statistical_tests.csv")

# =============================================================================
# QUESTION 2: Are There Distinct Types of GO Routes?
# =============================================================================

print("\n" + "=" * 80)
print("QUESTION 2: CLUSTERING - TYPES OF GO ROUTES")
print("=" * 80)

# Features for clustering
cluster_features = [
    'separation_at_throw',
    'separation_at_arrival',
    'closing_speed',
    'max_speed',
    'lateral_deviation',
    'air_yards'
]

# Prepare data for clustering
cluster_data = metrics_df[cluster_features].dropna()
cluster_indices = cluster_data.index

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_data)

# Find optimal number of clusters using elbow method
inertias = []
K_range = range(2, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot elbow curve
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.savefig(f'{OUTPUT_DIR}figures/q2_elbow_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q2_elbow_curve.png")

# Use k=4 clusters (or adjust based on elbow)
n_clusters = 4
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# Add cluster labels to dataframe
metrics_df.loc[cluster_indices, 'cluster'] = cluster_labels

# PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Plot clusters
plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='Cluster')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.title('GO Route Clusters (PCA Visualization)')
plt.savefig(f'{OUTPUT_DIR}figures/q2_cluster_pca.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q2_cluster_pca.png")

# Cluster profiles
cluster_profiles = metrics_df.groupby('cluster')[cluster_features + ['is_complete']].mean()
print("\nCluster Profiles:")
print(cluster_profiles.round(2))

cluster_profiles.to_csv(f'{OUTPUT_DIR}results/q2_cluster_profiles.csv')
print(f"\nSaved: results/q2_cluster_profiles.csv")

# Cluster completion rates
cluster_completion = metrics_df.groupby('cluster').agg({
    'is_complete': ['mean', 'count']
}).round(3)
cluster_completion.columns = ['completion_rate', 'count']
print("\nCluster Completion Rates:")
print(cluster_completion)

cluster_completion.to_csv(f'{OUTPUT_DIR}results/q2_cluster_completion_rates.csv')
print(f"\nSaved: results/q2_cluster_completion_rates.csv")

# Radar chart for cluster profiles
def radar_chart(cluster_profiles, features, title):
    """Create radar chart comparing clusters."""
    from math import pi

    # Normalize features to 0-1 scale for radar chart
    normalized = cluster_profiles[features].copy()
    for col in features:
        min_val = normalized[col].min()
        max_val = normalized[col].max()
        if max_val > min_val:
            normalized[col] = (normalized[col] - min_val) / (max_val - min_val)

    # Number of variables
    num_vars = len(features)

    # Compute angle for each axis
    angles = [n / float(num_vars) * 2 * pi for n in range(num_vars)]
    angles += angles[:1]

    # Initialize plot
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    # Draw one axis per variable and add labels
    plt.xticks(angles[:-1], [f.replace('_', '\n') for f in features], size=10)

    # Draw cluster profiles
    colors = plt.cm.viridis(np.linspace(0, 1, len(normalized)))

    for idx, (cluster_id, row) in enumerate(normalized.iterrows()):
        values = row.tolist()
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=f'Cluster {int(cluster_id)}', color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])

    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.title(title, size=14, y=1.08)

    return fig

fig = radar_chart(cluster_profiles, cluster_features, 'GO Route Cluster Profiles')
plt.savefig(f'{OUTPUT_DIR}figures/q2_cluster_radar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q2_cluster_radar.png")

# =============================================================================
# QUESTION 3: Can We Predict Completion Probability?
# =============================================================================

print("\n" + "=" * 80)
print("QUESTION 3: LOGISTIC REGRESSION - COMPLETION PREDICTION")
print("=" * 80)

# Features for prediction
pred_features = [
    'separation_at_throw',
    'separation_at_arrival',
    'closing_speed',
    'max_speed',
    'lateral_deviation',
    'air_yards',
    'defenders_in_box'
]

# Prepare data
pred_data = metrics_df[pred_features + ['is_complete']].dropna()
X = pred_data[pred_features]
y = pred_data['is_complete']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize
scaler_pred = StandardScaler()
X_train_scaled = scaler_pred.fit_transform(X_train)
X_test_scaled = scaler_pred.transform(X_test)

# Logistic Regression
logreg = LogisticRegression(random_state=42, max_iter=1000)
logreg.fit(X_train_scaled, y_train)

# Predictions
y_pred = logreg.predict(X_test_scaled)
y_pred_proba = logreg.predict_proba(X_test_scaled)[:, 1]

# Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC Score: {roc_auc:.3f}")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve: GO Route Completion Prediction')
plt.legend()
plt.savefig(f'{OUTPUT_DIR}figures/q3_roc_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q3_roc_curve.png")

# Feature importance (coefficients)
coef_df = pd.DataFrame({
    'feature': pred_features,
    'coefficient': logreg.coef_[0],
    'abs_coefficient': np.abs(logreg.coef_[0])
}).sort_values('abs_coefficient', ascending=False)

print("\nFeature Coefficients (sorted by importance):")
print(coef_df.to_string(index=False))

coef_df.to_csv(f'{OUTPUT_DIR}results/q3_model_coefficients.csv', index=False)
print(f"\nSaved: results/q3_model_coefficients.csv")

# Plot coefficients
plt.figure(figsize=(10, 6))
colors = ['green' if c > 0 else 'red' for c in coef_df['coefficient']]
plt.barh(coef_df['feature'], coef_df['coefficient'], color=colors)
plt.xlabel('Coefficient')
plt.title('Logistic Regression Coefficients\n(Positive = Increases Completion Probability)')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}figures/q3_coefficients.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q3_coefficients.png")

# =============================================================================
# QUESTION 4: How Do Defenders Recover?
# =============================================================================

print("\n" + "=" * 80)
print("QUESTION 4: DEFENDER RECOVERY ANALYSIS")
print("=" * 80)

# Analyze closing speed patterns
recovery_analysis = metrics_df.groupby('is_complete').agg({
    'closing_speed': ['mean', 'std', 'min', 'max'],
    'separation_at_throw': 'mean',
    'separation_at_arrival': 'mean',
    'separation_change': 'mean'
}).round(2)

print("\nDefender Recovery by Outcome:")
print(recovery_analysis)

# Scatter plot: separation at throw vs arrival
plt.figure(figsize=(12, 8))

completions = metrics_df[metrics_df['is_complete'] == 1]
incompletions = metrics_df[metrics_df['is_complete'] == 0]

plt.scatter(incompletions['separation_at_throw'], incompletions['separation_at_arrival'],
            alpha=0.5, label='Incomplete', color='red', s=50)
plt.scatter(completions['separation_at_throw'], completions['separation_at_arrival'],
            alpha=0.5, label='Complete', color='green', s=50)

# Add diagonal line (no change)
max_val = max(metrics_df['separation_at_throw'].max(), metrics_df['separation_at_arrival'].max())
plt.plot([0, max_val], [0, max_val], 'k--', label='No Change', linewidth=1)

plt.xlabel('Separation at Throw (yards)')
plt.ylabel('Separation at Arrival (yards)')
plt.title('Defender Recovery: Separation at Throw vs Arrival')
plt.legend()
plt.savefig(f'{OUTPUT_DIR}figures/q4_separation_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q4_separation_scatter.png")

# Closing speed distribution
plt.figure(figsize=(12, 6))
plt.hist(completions['closing_speed'].dropna(), bins=30, alpha=0.5, label='Complete', color='green')
plt.hist(incompletions['closing_speed'].dropna(), bins=30, alpha=0.5, label='Incomplete', color='red')
plt.xlabel('Closing Speed (yards/second)')
plt.ylabel('Frequency')
plt.title('Distribution of Defender Closing Speed')
plt.legend()
plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
plt.savefig(f'{OUTPUT_DIR}figures/q4_closing_speed_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q4_closing_speed_dist.png")

# Save recovery analysis
recovery_analysis.to_csv(f'{OUTPUT_DIR}results/q4_defender_recovery.csv')
print(f"Saved: results/q4_defender_recovery.csv")

# =============================================================================
# QUESTION 5: Where Are GO Routes Most Effective? (Hot Zones)
# =============================================================================

print("\n" + "=" * 80)
print("QUESTION 5: HOT ZONES - FIELD POSITION ANALYSIS")
print("=" * 80)

# Create field zones
def create_zones(df):
    """Create field zones for analysis."""
    df = df.copy()

    # Horizontal zones (field length)
    df['x_zone'] = pd.cut(df['end_x'],
                          bins=[0, 30, 50, 70, 90, 120],
                          labels=['0-30', '30-50', '50-70', '70-90', '90-120'])

    # Vertical zones (field width)
    df['y_zone'] = pd.cut(df['end_y'],
                          bins=[0, 17.7, 35.5, 53.3],
                          labels=['Left', 'Middle', 'Right'])

    return df

metrics_df = create_zones(metrics_df)

# Hot zone completion rates
hot_zones = metrics_df.groupby(['x_zone', 'y_zone']).agg({
    'is_complete': ['mean', 'count']
}).round(3)
hot_zones.columns = ['completion_rate', 'attempts']
hot_zones = hot_zones.reset_index()

print("\nHot Zone Completion Rates:")
print(hot_zones.to_string(index=False))

hot_zones.to_csv(f'{OUTPUT_DIR}results/q5_hot_zones.csv', index=False)
print(f"\nSaved: results/q5_hot_zones.csv")

# Heatmap
pivot_table = metrics_df.pivot_table(
    values='is_complete',
    index='y_zone',
    columns='x_zone',
    aggfunc='mean'
)

plt.figure(figsize=(12, 6))
sns.heatmap(pivot_table, annot=True, fmt='.2f', cmap='RdYlGn',
            vmin=0, vmax=1, center=0.5)
plt.title('GO Route Completion Rate by Field Position')
plt.xlabel('Field Position (yards from own end zone)')
plt.ylabel('Field Width')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}figures/q5_hot_zones_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q5_hot_zones_heatmap.png")

# Field scatter plot
plt.figure(figsize=(14, 8))

# Draw field
plt.axhline(y=26.65, color='white', linestyle='--', alpha=0.5)  # Midfield line
plt.axvline(x=10, color='white', linestyle='-', alpha=0.3)  # End zone
plt.axvline(x=110, color='white', linestyle='-', alpha=0.3)  # End zone

# Plot incompletions first (bottom layer), then completions on top
plt.scatter(incompletions['end_x'], incompletions['end_y'],
            alpha=0.6, label='Incomplete', color='#ff4444', s=40, edgecolors='darkred', linewidth=0.5)
plt.scatter(completions['end_x'], completions['end_y'],
            alpha=0.7, label='Complete', color='#44ff44', s=40, edgecolors='darkgreen', linewidth=0.5)

plt.xlim(0, 120)
plt.ylim(0, 53.3)
plt.xlabel('Field Position (yards)')
plt.ylabel('Field Width (yards)')
plt.title('GO Route Target Locations')
plt.legend(loc='upper left')
plt.gca().set_facecolor('#1a5c1a')  # Darker green field for better contrast
plt.savefig(f'{OUTPUT_DIR}figures/q5_field_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: figures/q5_field_scatter.png")

# =============================================================================
# ADDITIONAL: Coverage Type Analysis
# =============================================================================

print("\n" + "=" * 80)
print("BONUS: COVERAGE TYPE ANALYSIS")
print("=" * 80)

# Completion rate by coverage type
coverage_analysis = metrics_df.groupby('man_zone').agg({
    'is_complete': ['mean', 'count'],
    'separation_at_arrival': 'mean',
    'closing_speed': 'mean'
}).round(3)
coverage_analysis.columns = ['completion_rate', 'count', 'avg_separation', 'avg_closing_speed']

print("\nGO Route Success by Coverage Type:")
print(coverage_analysis)

coverage_analysis.to_csv(f'{OUTPUT_DIR}results/bonus_coverage_analysis.csv')
print(f"\nSaved: results/bonus_coverage_analysis.csv")

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE - SUMMARY")
print("=" * 80)

print(f"""
Total GO Routes Analyzed: {len(metrics_df)}
  - Completions: {metrics_df['is_complete'].sum()} ({metrics_df['is_complete'].mean():.1%})
  - Incompletions: {(1 - metrics_df['is_complete']).sum()}

Key Findings:
  - Avg Separation at Throw: {metrics_df['separation_at_throw'].mean():.2f} yards
  - Avg Separation at Arrival: {metrics_df['separation_at_arrival'].mean():.2f} yards
  - Avg Closing Speed: {metrics_df['closing_speed'].mean():.2f} yards/sec
  - Model ROC-AUC: {roc_auc:.3f}

Files Generated:
  Figures: {len(glob(f'{OUTPUT_DIR}figures/*.png'))} PNG files
  Results: {len(glob(f'{OUTPUT_DIR}results/*.csv'))} CSV files
""")

print("=" * 80)
print("EXPORT COMPLETE - Ready for portfolio!")
print("=" * 80)
