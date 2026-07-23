"""
Data preprocessing and feature engineering for OULAD student dropout prediction.
Creates multi-source behavioral features for early warning at different time points.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
import pickle

np.random.seed(42)
DATA_DIR = r"D:\datasets\education\OULAD"
PROCESSED_DIR = r"d:\ResearchPaperPrepare\12_Student_Dropout\data\processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)

print("Loading raw data...")
courses = pd.read_csv(os.path.join(DATA_DIR, 'courses.csv'))
assessments = pd.read_csv(os.path.join(DATA_DIR, 'assessments.csv'))
vle = pd.read_csv(os.path.join(DATA_DIR, 'vle.csv'))
student_info = pd.read_csv(os.path.join(DATA_DIR, 'studentInfo.csv'))
student_reg = pd.read_csv(os.path.join(DATA_DIR, 'studentRegistration.csv'))
student_assess = pd.read_csv(os.path.join(DATA_DIR, 'studentAssessment.csv'))
student_vle = pd.read_csv(os.path.join(DATA_DIR, 'studentVle.csv'))

print(f"Loaded {len(student_info)} students")

# Target: Withdrawn = 1, others = 0
student_info['dropout'] = (student_info['final_result'] == 'Withdrawn').astype(int)

# =================== DEMOGRAPHIC FEATURES ===================
def encode_demographics(df):
    df = df.copy()
    le_gender = LabelEncoder()
    df['gender_enc'] = le_gender.fit_transform(df['gender'])
    
    le_region = LabelEncoder()
    df['region_enc'] = le_region.fit_transform(df['region'])
    
    le_edu = LabelEncoder()
    df['highest_education_enc'] = le_edu.fit_transform(df['highest_education'])
    
    le_imd = LabelEncoder()
    df['imd_band_enc'] = le_imd.fit_transform(df['imd_band'])
    
    le_age = LabelEncoder()
    df['age_band_enc'] = le_age.fit_transform(df['age_band'])
    
    df['disability_enc'] = (df['disability'] == 'Y').astype(int)
    
    return df, {
        'gender': le_gender, 'region': le_region,
        'education': le_edu, 'imd': le_imd, 'age': le_age
    }

student_info, encoders = encode_demographics(student_info)

# =================== ASSESSMENT FEATURES ===================
assessments_merged = student_assess.merge(assessments, on='id_assessment', how='left')

def get_assessment_features(df_assess, cutoff_day):
    """Get assessment features up to cutoff_day."""
    sub = df_assess[df_assess['date_submitted'] <= cutoff_day]
    
    feats = sub.groupby('id_student').agg(
        n_assessments=('score', 'count'),
        mean_score=('score', 'mean'),
        max_score=('score', 'max'),
        min_score=('score', 'min'),
        std_score=('score', 'std'),
        total_weight=('weight', 'sum'),
    ).reset_index()
    
    feats['std_score'] = feats['std_score'].fillna(0)
    feats['mean_score'] = feats['mean_score'].fillna(0)
    feats['max_score'] = feats['max_score'].fillna(0)
    feats['min_score'] = feats['min_score'].fillna(0)
    feats['n_assessments'] = feats['n_assessments'].fillna(0)
    feats['total_weight'] = feats['total_weight'].fillna(0)
    
    # TMA vs CMA scores
    tma = sub[sub['assessment_type'] == 'TMA'].groupby('id_student').agg(
        tma_mean=('score', 'mean'),
        tma_count=('score', 'count')
    ).reset_index()
    cma = sub[sub['assessment_type'] == 'CMA'].groupby('id_student').agg(
        cma_mean=('score', 'mean'),
        cma_count=('score', 'count')
    ).reset_index()
    
    feats = feats.merge(tma, on='id_student', how='left')
    feats = feats.merge(cma, on='id_student', how='left')
    feats[['tma_mean', 'tma_count', 'cma_mean', 'cma_count']] = feats[['tma_mean', 'tma_count', 'cma_mean', 'cma_count']].fillna(0)
    
    return feats

# =================== VLE BEHAVIOR FEATURES ===================
student_vle_merged = student_vle.merge(vle[['id_site', 'activity_type']], on='id_site', how='left')

def get_vle_features(df_vle, cutoff_day):
    """Get VLE interaction features up to cutoff_day."""
    sub = df_vle[df_vle['date'] <= cutoff_day]
    
    # Overall activity
    overall = sub.groupby('id_student').agg(
        total_clicks=('sum_click', 'sum'),
        total_interactions=('sum_click', 'count'),
        mean_clicks_per_day=('sum_click', 'mean'),
        max_clicks_day=('sum_click', 'max'),
        active_days=('date', 'nunique'),
    ).reset_index()
    
    overall['mean_clicks_per_day'] = overall['mean_clicks_per_day'].fillna(0)
    overall['max_clicks_day'] = overall['max_clicks_day'].fillna(0)
    overall['active_days'] = overall['active_days'].fillna(0)
    
    # Activity type breakdown
    type_feats = sub.groupby(['id_student', 'activity_type'])['sum_click'].sum().unstack(fill_value=0).reset_index()
    type_feats.columns = ['id_student'] + [f'click_{c}' for c in type_feats.columns[1:]]
    
    # Early vs late engagement pattern
    early = sub[sub['date'] <= cutoff_day // 2].groupby('id_student')['sum_click'].sum().reset_index()
    early.columns = ['id_student', 'early_clicks']
    late = sub[(sub['date'] > cutoff_day // 2) & (sub['date'] <= cutoff_day)].groupby('id_student')['sum_click'].sum().reset_index()
    late.columns = ['id_student', 'late_clicks']
    
    overall = overall.merge(type_feats, on='id_student', how='left')
    overall = overall.merge(early, on='id_student', how='left')
    overall = overall.merge(late, on='id_student', how='left')
    overall = overall.fillna(0)
    
    # Engagement regularity (std of daily clicks)
    daily = sub.groupby(['id_student', 'date'])['sum_click'].sum().reset_index()
    daily_std = daily.groupby('id_student')['sum_click'].std().reset_index()
    daily_std.columns = ['id_student', 'daily_click_std']
    daily_std['daily_click_std'] = daily_std['daily_click_std'].fillna(0)
    
    overall = overall.merge(daily_std, on='id_student', how='left')
    overall['daily_click_std'] = overall['daily_click_std'].fillna(0)
    
    return overall

# =================== REGISTRATION FEATURES ===================
student_reg['early_reg'] = (student_reg['date_registration'] < 0).astype(int)
# Note: unregistered is removed to prevent data leakage

# =================== BUILD DATASETS FOR DIFFERENT TIME POINTS ===================
time_points = [30, 60, 90, 120]  # days
labels = ['week4', 'week8', 'week12', 'week16']

demo_cols = ['gender_enc', 'region_enc', 'highest_education_enc', 'imd_band_enc',
             'age_band_enc', 'num_of_prev_attempts', 'studied_credits', 'disability_enc']

reg_cols = ['date_registration', 'early_reg']

for cutoff, label in zip(time_points, labels):
    print(f"\nBuilding dataset for {label} (cutoff={cutoff} days)...")
    
    base = student_info[['id_student', 'code_module', 'code_presentation', 'dropout'] + demo_cols].copy()
    
    # Add registration features
    base = base.merge(student_reg[['id_student'] + reg_cols], on='id_student', how='left')
    base['date_registration'] = base['date_registration'].fillna(0)
    
    # Add assessment features
    assess_feats = get_assessment_features(assessments_merged, cutoff)
    base = base.merge(assess_feats, on='id_student', how='left')
    base = base.fillna(0)
    
    # Add VLE features
    vle_feats = get_vle_features(student_vle_merged, cutoff)
    base = base.merge(vle_feats, on='id_student', how='left')
    base = base.fillna(0)
    
    # Add temporal indicator
    base['cutoff_day'] = cutoff
    
    # Save
    out_path = os.path.join(PROCESSED_DIR, f'dataset_{label}.csv')
    base.to_csv(out_path, index=False)
    
    n_dropout = base['dropout'].sum()
    print(f"  Samples: {len(base)}, Dropouts: {n_dropout} ({100*n_dropout/len(base):.1f}%)")
    print(f"  Features: {base.shape[1]}")
    print(f"  Saved to {out_path}")

# Save encoders and feature info
with open(os.path.join(PROCESSED_DIR, 'encoders.pkl'), 'wb') as f:
    pickle.dump(encoders, f)

# Save feature list for reference
feature_info = {
    'demographic': demo_cols,
    'registration': reg_cols,
    'assessment': list(assess_feats.columns[1:]),
    'vle': list(vle_feats.columns[1:]),
}
with open(os.path.join(PROCESSED_DIR, 'feature_info.pkl'), 'wb') as f:
    pickle.dump(feature_info, f)

print("\nPreprocessing complete!")
