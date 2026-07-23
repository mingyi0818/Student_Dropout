"""
Statistical analysis: paired t-tests, confidence intervals, effect sizes.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import json
from config import RESULTS_DIR

# Load results
main_df = pd.read_csv(os.path.join(RESULTS_DIR, 'main_results.csv'))
ablation_df = pd.read_csv(os.path.join(RESULTS_DIR, 'ablation_results.csv'))
sens_df = pd.read_csv(os.path.join(RESULTS_DIR, 'sensitivity_results.csv'))

results = {}

# =================== Main Results Summary ===================
print("=" * 60)
print("MAIN RESULTS SUMMARY")
print("=" * 60)

summary = main_df.groupby(['model', 'time_point']).agg({
    'accuracy': ['mean', 'std'],
    'precision': ['mean', 'std'],
    'recall': ['mean', 'std'],
    'f1': ['mean', 'std'],
    'auc_roc': ['mean', 'std'],
    'auc_pr': ['mean', 'std'],
}).round(4)
print(summary)
results['main_summary'] = summary.to_dict()

# =================== Paired t-tests: MSFN vs Baselines ===================
print("\n" + "=" * 60)
print("PAIRED T-TESTS (MSFN vs Baselines)")
print("=" * 60)

t_test_results = []
for time_point in main_df['time_point'].unique():
    msfn_scores = main_df[(main_df['model'] == 'MSFN') & (main_df['time_point'] == time_point)]['auc_roc'].values
    
    for baseline in ['LR', 'RF', 'XGB', 'LGB', 'LSTM']:
        baseline_scores = main_df[(main_df['model'] == baseline) & (main_df['time_point'] == time_point)]['auc_roc'].values
        
        if len(msfn_scores) == len(baseline_scores) and len(msfn_scores) > 1:
            t_stat, p_value = stats.ttest_rel(msfn_scores, baseline_scores)
            cohen_d = (msfn_scores.mean() - baseline_scores.mean()) / np.sqrt(
                ((len(msfn_scores)-1)*msfn_scores.std(ddof=1)**2 + 
                 (len(baseline_scores)-1)*baseline_scores.std(ddof=1)**2) / 
                (len(msfn_scores) + len(baseline_scores) - 2)
            )
            
            t_test_results.append({
                'time_point': time_point,
                'baseline': baseline,
                'msfn_mean': msfn_scores.mean(),
                'baseline_mean': baseline_scores.mean(),
                'diff': msfn_scores.mean() - baseline_scores.mean(),
                't_statistic': t_stat,
                'p_value': p_value,
                'cohen_d': cohen_d,
                'significant': p_value < 0.05,
                'df': len(msfn_scores) - 1
            })
            
            print(f"{time_point} | MSFN vs {baseline}: t={t_stat:.3f}, p={p_value:.4f}, d={cohen_d:.3f}, "
                  f"significant={p_value < 0.05}")

t_test_df = pd.DataFrame(t_test_results)
t_test_df.to_csv(os.path.join(RESULTS_DIR, 'ttest_results.csv'), index=False)
results['ttests'] = t_test_results

# =================== 95% Confidence Intervals ===================
print("\n" + "=" * 60)
print("95% CONFIDENCE INTERVALS")
print("=" * 60)

ci_results = []
for time_point in main_df['time_point'].unique():
    for model in main_df['model'].unique():
        scores = main_df[(main_df['model'] == model) & (main_df['time_point'] == time_point)]['auc_roc'].values
        mean = scores.mean()
        sem = stats.sem(scores)
        ci_low, ci_high = stats.t.interval(0.95, len(scores)-1, loc=mean, scale=sem)
        
        ci_results.append({
            'time_point': time_point,
            'model': model,
            'metric': 'auc_roc',
            'mean': mean,
            'std': scores.std(),
            'ci_lower': ci_low,
            'ci_upper': ci_high,
            'n': len(scores)
        })
        print(f"{time_point} | {model}: AUC={mean:.4f} [{ci_low:.4f}, {ci_high:.4f}]")

ci_df = pd.DataFrame(ci_results)
ci_df.to_csv(os.path.join(RESULTS_DIR, 'confidence_intervals.csv'), index=False)
results['ci'] = ci_results

# =================== Ablation Summary ===================
print("\n" + "=" * 60)
print("ABLATION STUDY SUMMARY")
print("=" * 60)

abl_summary = ablation_df.groupby('config').agg({
    'accuracy': ['mean', 'std'],
    'f1': ['mean', 'std'],
    'auc_roc': ['mean', 'std'],
}).round(4)
print(abl_summary)
results['ablation_summary'] = abl_summary.to_dict()

# Elasticity calculation for sensitivity
print("\n" + "=" * 60)
print("PARAMETER SENSITIVITY (Elasticity)")
print("=" * 60)

elasticity_results = []
for param in sens_df['param'].unique():
    sub = sens_df[sens_df['param'] == param].sort_values('value')
    if len(sub) >= 2:
        # Calculate elasticity: (delta_perf / perf_base) / (delta_param / param_base)
        base_perf = sub['auc_roc'].iloc[len(sub)//2]
        base_param = sub['value'].iloc[len(sub)//2]
        
        for _, row in sub.iterrows():
            if row['value'] != base_param:
                delta_perf = row['auc_roc'] - base_perf
                delta_param = row['value'] - base_param
                elasticity = (delta_perf / base_perf) / (delta_param / base_param) if base_param != 0 else 0
                
                # Classify sensitivity
                abs_el = abs(elasticity)
                if abs_el > 0.5:
                    level = 'High'
                elif abs_el > 0.2:
                    level = 'Medium'
                else:
                    level = 'Low'
                
                elasticity_results.append({
                    'parameter': param,
                    'value': row['value'],
                    'auc_roc': row['auc_roc'],
                    'elasticity': elasticity,
                    'sensitivity_level': level
                })
                print(f"{param}={row['value']}: AUC={row['auc_roc']:.4f}, Elasticity={elasticity:.3f} ({level})")

el_df = pd.DataFrame(elasticity_results)
el_df.to_csv(os.path.join(RESULTS_DIR, 'elasticity_results.csv'), index=False)
results['elasticity'] = elasticity_results

# =================== Early Warning Performance ===================
print("\n" + "=" * 60)
print("EARLY WARNING PERFORMANCE")
print("=" * 60)

early_results = []
for time_point in main_df['time_point'].unique():
    msfn_scores = main_df[(main_df['model'] == 'MSFN') & (main_df['time_point'] == time_point)]
    early_results.append({
        'time_point': time_point,
        'accuracy_mean': msfn_scores['accuracy'].mean(),
        'accuracy_std': msfn_scores['accuracy'].std(),
        'f1_mean': msfn_scores['f1'].mean(),
        'f1_std': msfn_scores['f1'].std(),
        'auc_roc_mean': msfn_scores['auc_roc'].mean(),
        'auc_roc_std': msfn_scores['auc_roc'].std(),
    })

early_df = pd.DataFrame(early_results)
early_df.to_csv(os.path.join(RESULTS_DIR, 'early_warning_results.csv'), index=False)
print(early_df)
results['early_warning'] = early_results

# Save all statistics
with open(os.path.join(RESULTS_DIR, 'statistics_summary.json'), 'w') as f:
    json.dump(results, f, indent=2, default=str)

print("\nAll statistical analyses saved!")
