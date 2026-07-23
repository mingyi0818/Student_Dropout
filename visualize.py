"""
Generate high-quality plots for the paper.
Resolution: >300dpi, format: PNG/SVG
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 300

from config import RESULTS_DIR, PLOTS_DIR

# Load data
main_df = pd.read_csv(os.path.join(RESULTS_DIR, 'main_results.csv'))
ablation_df = pd.read_csv(os.path.join(RESULTS_DIR, 'ablation_results.csv'))
sens_df = pd.read_csv(os.path.join(RESULTS_DIR, 'sensitivity_results.csv'))

# =================== Figure 1: Model Architecture Diagram (simplified) ===================
# This is a conceptual diagram - we'll create it programmatically
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis('off')

# Title
ax.text(5, 5.7, 'Multi-Source Fusion Network (MSFN) Architecture', 
        ha='center', fontsize=14, fontweight='bold')

# Input sources
sources = [
    (1, 4.2, 'Demographic\nFeatures', '#E8F4FD'),
    (3.5, 4.2, 'Assessment\nFeatures', '#E8F8E8'),
    (6, 4.2, 'VLE Behavior\nFeatures', '#FFF4E6'),
]
for x, y, label, color in sources:
    rect = plt.Rectangle((x-0.8, y-0.5), 1.6, 1, facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=9)

# Encoders
encoders = [
    (1, 3.0, 'Source\nEncoder'),
    (3.5, 3.0, 'Source\nEncoder'),
    (6, 3.0, 'Source\nEncoder'),
]
for x, y, label in encoders:
    rect = plt.Rectangle((x-0.7, y-0.4), 1.4, 0.8, facecolor='#D6EAF8', edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=8)

# Cross-modal attention
rect = plt.Rectangle((2.5, 1.8), 2, 0.7, facecolor='#FADBD8', edgecolor='black', linewidth=1.5)
ax.add_patch(rect)
ax.text(3.5, 2.15, 'Cross-Modal Attention', ha='center', va='center', fontsize=9, fontweight='bold')

# Fusion
rect = plt.Rectangle((2.5, 0.9), 2, 0.6, facecolor='#E8DAEF', edgecolor='black', linewidth=1.5)
ax.add_patch(rect)
ax.text(3.5, 1.2, 'Temporal Fusion', ha='center', va='center', fontsize=9)

# Output
rect = plt.Rectangle((3.0, 0.1), 1, 0.5, facecolor='#D5F5E3', edgecolor='black', linewidth=1.5)
ax.add_patch(rect)
ax.text(3.5, 0.35, 'Dropout\nPrediction', ha='center', va='center', fontsize=8)

# Arrows
arrow_style = dict(arrowstyle='->', color='black', lw=1.2)
for x in [1, 3.5, 6]:
    ax.annotate('', xy=(x, 3.4), xytext=(x, 3.7), arrowprops=arrow_style)
    ax.annotate('', xy=(3.5, 2.5), xytext=(x, 2.6), arrowprops=arrow_style)
ax.annotate('', xy=(3.5, 1.8), xytext=(3.5, 1.5), arrowprops=arrow_style)
ax.annotate('', xy=(3.5, 0.9), xytext=(3.5, 0.6), arrowprops=arrow_style)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'figure1_architecture.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(PLOTS_DIR, 'figure1_architecture.svg'), bbox_inches='tight')
plt.close()
print("Figure 1 saved")

# =================== Figure 2: Performance Comparison ===================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

metrics = ['accuracy', 'f1', 'auc_roc']
metric_names = ['Accuracy', 'F1-Score', 'AUC-ROC']

for ax, metric, name in zip(axes, metrics, metric_names):
    pivot = main_df.groupby(['time_point', 'model'])[metric].agg(['mean', 'std']).reset_index()
    pivot = pivot.pivot(index='time_point', columns='model', values='mean')
    err = main_df.groupby(['time_point', 'model'])[metric].agg(['mean', 'std']).reset_index()
    err = err.pivot(index='time_point', columns='model', values='std')
    
    pivot.plot(kind='bar', ax=ax, yerr=err, capsize=3, width=0.8)
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_ylabel(name, fontsize=10)
    ax.set_xlabel('Time Point', fontsize=10)
    ax.legend(title='Model', fontsize=8, loc='lower right')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'figure2_performance_comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(PLOTS_DIR, 'figure2_performance_comparison.svg'), bbox_inches='tight')
plt.close()
print("Figure 2 saved")

# =================== Figure 3: Ablation Study ===================
fig, ax = plt.subplots(figsize=(10, 5))

abl_summary = ablation_df.groupby('config').agg({
    'accuracy': ['mean', 'std'],
    'f1': ['mean', 'std'],
    'auc_roc': ['mean', 'std'],
}).reset_index()

configs = abl_summary['config'].values
x = np.arange(len(configs))
width = 0.25

acc_means = abl_summary[('accuracy', 'mean')].values
acc_stds = abl_summary[('accuracy', 'std')].values
f1_means = abl_summary[('f1', 'mean')].values
f1_stds = abl_summary[('f1', 'std')].values
auc_means = abl_summary[('auc_roc', 'mean')].values
auc_stds = abl_summary[('auc_roc', 'std')].values

bars1 = ax.bar(x - width, acc_means, width, yerr=acc_stds, label='Accuracy', capsize=3, color='#3498DB')
bars2 = ax.bar(x, f1_means, width, yerr=f1_stds, label='F1-Score', capsize=3, color='#E74C3C')
bars3 = ax.bar(x + width, auc_means, width, yerr=auc_stds, label='AUC-ROC', capsize=3, color='#2ECC71')

ax.set_ylabel('Score', fontsize=11)
ax.set_title('Ablation Study: Component Contribution Analysis', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(configs, rotation=15, ha='right', fontsize=9)
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'figure3_ablation.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(PLOTS_DIR, 'figure3_ablation.svg'), bbox_inches='tight')
plt.close()
print("Figure 3 saved")

# =================== Figure 4: Parameter Sensitivity ===================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, param in enumerate(sens_df['param'].unique()):
    ax = axes[idx]
    sub = sens_df[sens_df['param'] == param].sort_values('value')
    
    ax.plot(sub['value'], sub['auc_roc'], marker='o', linewidth=2, markersize=8, color='#8E44AD')
    ax.fill_between(sub['value'], sub['auc_roc'] - 0.005, sub['auc_roc'] + 0.005, alpha=0.2, color='#8E44AD')
    ax.set_title(f'Sensitivity: {param}', fontsize=11, fontweight='bold')
    ax.set_xlabel(param, fontsize=10)
    ax.set_ylabel('AUC-ROC', fontsize=10)
    ax.grid(alpha=0.3)
    
    # Annotate best
    best_idx = sub['auc_roc'].idxmax()
    best_row = sub.loc[best_idx]
    ax.scatter([best_row['value']], [best_row['auc_roc']], color='red', s=100, zorder=5, marker='*')

plt.suptitle('Hyperparameter Sensitivity Analysis', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'figure4_sensitivity.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(PLOTS_DIR, 'figure4_sensitivity.svg'), bbox_inches='tight')
plt.close()
print("Figure 4 saved")

# =================== Figure 5: Early Warning Timeline ===================
fig, ax = plt.subplots(figsize=(10, 5))

early_df = main_df[main_df['model'] == 'MSFN'].groupby('time_point').agg({
    'accuracy': ['mean', 'std'],
    'f1': ['mean', 'std'],
    'auc_roc': ['mean', 'std'],
}).reset_index()

time_map = {'week4': 4, 'week8': 8, 'week12': 12, 'week16': 16}
early_df['week'] = early_df['time_point'].map(time_map)

ax.plot(early_df['week'], early_df[('accuracy', 'mean')], marker='o', label='Accuracy', linewidth=2, markersize=8)
ax.fill_between(early_df['week'], 
                early_df[('accuracy', 'mean')] - early_df[('accuracy', 'std')],
                early_df[('accuracy', 'mean')] + early_df[('accuracy', 'std')], alpha=0.2)

ax.plot(early_df['week'], early_df[('f1', 'mean')], marker='s', label='F1-Score', linewidth=2, markersize=8)
ax.fill_between(early_df['week'], 
                early_df[('f1', 'mean')] - early_df[('f1', 'std')],
                early_df[('f1', 'mean')] + early_df[('f1', 'std')], alpha=0.2)

ax.plot(early_df['week'], early_df[('auc_roc', 'mean')], marker='^', label='AUC-ROC', linewidth=2, markersize=8)
ax.fill_between(early_df['week'], 
                early_df[('auc_roc', 'mean')] - early_df[('auc_roc', 'std')],
                early_df[('auc_roc', 'mean')] + early_df[('auc_roc', 'std')], alpha=0.2)

ax.set_xlabel('Course Week', fontsize=11)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('MSFN Early Warning Performance Over Time', fontsize=12, fontweight='bold')
ax.legend(fontsize=10, loc='lower right')
ax.grid(alpha=0.3)
ax.set_xticks(early_df['week'])
ax.set_ylim(0.75, 1.0)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'figure5_early_warning.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(PLOTS_DIR, 'figure5_early_warning.svg'), bbox_inches='tight')
plt.close()
print("Figure 5 saved")

print("\nAll figures generated successfully!")
