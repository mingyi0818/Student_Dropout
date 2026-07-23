"""
Training and evaluation script for all models.
Runs baselines, proposed model, ablation studies, and statistical analysis.
"""
import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix,
                            precision_recall_curve, auc)
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from config import *
from models import MultiSourceFusionNetwork, LSTMBaseline

# Check for optional libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("LightGBM not available")

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =================== Data Loading ===================

def load_dataset(time_point):
    df = pd.read_csv(os.path.join(DATA_DIR, f'dataset_{time_point}.csv'))
    
    # Identify feature groups
    demo_cols = ['gender_enc', 'region_enc', 'highest_education_enc', 'imd_band_enc',
                 'age_band_enc', 'num_of_prev_attempts', 'studied_credits', 'disability_enc']
    reg_cols = ['date_registration', 'early_reg']
    
    assess_cols = [c for c in df.columns if c.startswith('n_') or c.startswith('mean_') 
                   or c.startswith('max_') or c.startswith('min_') or c.startswith('std_')
                   or c.startswith('total_') or c.startswith('tma_') or c.startswith('cma_')]
    
    vle_cols = [c for c in df.columns if c.startswith('total_') or c.startswith('click_')
                or c.startswith('early_') or c.startswith('late_') or c.startswith('active_')
                or c.startswith('mean_') or c.startswith('max_') or c.startswith('daily_')]
    # Remove duplicates
    vle_cols = [c for c in vle_cols if c not in assess_cols and c not in demo_cols + reg_cols]
    
    y = df['dropout'].values
    ids = df['id_student'].values
    
    X_demo = df[demo_cols + reg_cols].values.astype(np.float32)
    X_assess = df[assess_cols].values.astype(np.float32) if assess_cols else np.zeros((len(df), 1), dtype=np.float32)
    X_vle = df[vle_cols].values.astype(np.float32) if vle_cols else np.zeros((len(df), 1), dtype=np.float32)
    
    return X_demo, X_assess, X_vle, y, ids, demo_cols + reg_cols, assess_cols, vle_cols

# =================== Metrics ===================

def compute_metrics(y_true, y_pred, y_prob):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auc_roc': roc_auc_score(y_true, y_prob),
        'auc_pr': auc(precision_recall_curve(y_true, y_prob)[1], 
                      precision_recall_curve(y_true, y_prob)[0])
    }

# =================== Baseline Training ===================

def train_baseline(model_name, X_train, y_train, X_val, y_val, seed=42):
    """Train a sklearn baseline model with grid search."""
    np.random.seed(seed)
    
    if model_name == 'LR':
        param_grid = {'C': [0.1, 1.0, 10.0]}
        model = LogisticRegression(max_iter=1000, random_state=seed, class_weight='balanced')
    elif model_name == 'RF':
        param_grid = {'n_estimators': [100, 200], 'max_depth': [10, 20, None]}
        model = RandomForestClassifier(random_state=seed, class_weight='balanced')
    elif model_name == 'XGB' and HAS_XGB:
        param_grid = {'max_depth': [3, 5], 'learning_rate': [0.05, 0.1], 'n_estimators': [100, 200]}
        model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', 
                                  random_state=seed, scale_pos_weight=2.0)
    elif model_name == 'LGB' and HAS_LGB:
        param_grid = {'max_depth': [3, 5], 'learning_rate': [0.05, 0.1], 'n_estimators': [100, 200]}
        model = lgb.LGBMClassifier(random_state=seed, class_weight='balanced', verbose=-1)
    else:
        return None
    
    # Simple manual grid search
    best_score = -1
    best_model = None
    
    from itertools import product
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    
    for combo in product(*values):
        params = dict(zip(keys, combo))
        m = model.set_params(**params)
        m.fit(X_train, y_train)
        prob = m.predict_proba(X_val)[:, 1]
        score = roc_auc_score(y_val, prob)
        if score > best_score:
            best_score = score
            best_model = m
    
    return best_model

def evaluate_baseline(model, X_test, y_test):
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return compute_metrics(y_test, pred, prob)

# =================== Deep Model Training ===================

def train_fusion_model(model, train_loader, val_loader, epochs=100, patience=15, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.BCEWithLogitsLoss()
    
    best_val_auc = 0
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in train_loader:
            demo, assess, vle, t_idx, y = [b.to(device) for b in batch]
            optimizer.zero_grad()
            logits, _ = model(demo, assess, vle, t_idx)
            loss = criterion(logits, y.float())
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        val_probs = []
        val_true = []
        with torch.no_grad():
            for batch in val_loader:
                demo, assess, vle, t_idx, y = [b.to(device) for b in batch]
                logits, _ = model(demo, assess, vle, t_idx)
                probs = torch.sigmoid(logits)
                val_probs.extend(probs.cpu().numpy())
                val_true.extend(y.cpu().numpy())
        
        val_auc = roc_auc_score(val_true, val_probs)
        scheduler.step(val_auc)
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return model

def evaluate_fusion(model, test_loader):
    model.eval()
    probs = []
    true = []
    with torch.no_grad():
        for batch in test_loader:
            demo, assess, vle, t_idx, y = [b.to(device) for b in batch]
            logits, _ = model(demo, assess, vle, t_idx)
            p = torch.sigmoid(logits)
            probs.extend(p.cpu().numpy())
            true.extend(y.cpu().numpy())
    
    pred = (np.array(probs) >= 0.5).astype(int)
    return compute_metrics(np.array(true), pred, np.array(probs))

# =================== Main Experiment Loop ===================

def run_experiments():
    all_results = []
    
    for time_point in TIME_POINTS:
        print(f"\n{'='*60}")
        print(f"Time Point: {time_point}")
        print(f"{'='*60}")
        
        X_demo, X_assess, X_vle, y, ids, demo_names, assess_names, vle_names = load_dataset(time_point)
        
        # Combine all features for baselines
        X_all = np.hstack([X_demo, X_assess, X_vle])
        
        for seed in RANDOM_SEEDS:
            print(f"\n--- Seed {seed} ---")
            
            # Split data
            X_train_all, X_test_all, y_train, y_test = train_test_split(
                X_all, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
            X_train_all, X_val_all, y_train, y_val = train_test_split(
                X_train_all, y_train, test_size=VAL_SIZE/(1-TEST_SIZE), random_state=seed, stratify=y_train)
            
            # Scale features
            scaler = StandardScaler()
            X_train_all = scaler.fit_transform(X_train_all)
            X_val_all = scaler.transform(X_val_all)
            X_test_all = scaler.transform(X_test_all)
            
            # Split back for fusion model
            demo_dim = X_demo.shape[1]
            assess_dim = X_assess.shape[1]
            vle_dim = X_vle.shape[1]
            
            X_train_demo = X_train_all[:, :demo_dim]
            X_train_assess = X_train_all[:, demo_dim:demo_dim+assess_dim]
            X_train_vle = X_train_all[:, demo_dim+assess_dim:]
            
            X_val_demo = X_val_all[:, :demo_dim]
            X_val_assess = X_val_all[:, demo_dim:demo_dim+assess_dim]
            X_val_vle = X_val_all[:, demo_dim+assess_dim:]
            
            X_test_demo = X_test_all[:, :demo_dim]
            X_test_assess = X_test_all[:, demo_dim:demo_dim+assess_dim]
            X_test_vle = X_test_all[:, demo_dim+assess_dim:]
            
            # Time index for this time point
            t_idx = TIME_POINTS.index(time_point)
            
            # ===== Baseline: Logistic Regression =====
            lr_model = train_baseline('LR', X_train_all, y_train, X_val_all, y_val, seed)
            lr_metrics = evaluate_baseline(lr_model, X_test_all, y_test)
            lr_metrics.update({'model': 'LR', 'time_point': time_point, 'seed': seed})
            all_results.append(lr_metrics)
            print(f"LR: Acc={lr_metrics['accuracy']:.4f}, F1={lr_metrics['f1']:.4f}, AUC={lr_metrics['auc_roc']:.4f}")
            
            # ===== Baseline: Random Forest =====
            rf_model = train_baseline('RF', X_train_all, y_train, X_val_all, y_val, seed)
            rf_metrics = evaluate_baseline(rf_model, X_test_all, y_test)
            rf_metrics.update({'model': 'RF', 'time_point': time_point, 'seed': seed})
            all_results.append(rf_metrics)
            print(f"RF: Acc={rf_metrics['accuracy']:.4f}, F1={rf_metrics['f1']:.4f}, AUC={rf_metrics['auc_roc']:.4f}")
            
            # ===== Baseline: XGBoost =====
            if HAS_XGB:
                xgb_model = train_baseline('XGB', X_train_all, y_train, X_val_all, y_val, seed)
                xgb_metrics = evaluate_baseline(xgb_model, X_test_all, y_test)
                xgb_metrics.update({'model': 'XGB', 'time_point': time_point, 'seed': seed})
                all_results.append(xgb_metrics)
                print(f"XGB: Acc={xgb_metrics['accuracy']:.4f}, F1={xgb_metrics['f1']:.4f}, AUC={xgb_metrics['auc_roc']:.4f}")
            
            # ===== Baseline: LightGBM =====
            if HAS_LGB:
                lgb_model = train_baseline('LGB', X_train_all, y_train, X_val_all, y_val, seed)
                lgb_metrics = evaluate_baseline(lgb_model, X_test_all, y_test)
                lgb_metrics.update({'model': 'LGB', 'time_point': time_point, 'seed': seed})
                all_results.append(lgb_metrics)
                print(f"LGB: Acc={lgb_metrics['accuracy']:.4f}, F1={lgb_metrics['f1']:.4f}, AUC={lgb_metrics['auc_roc']:.4f}")
            
            # ===== Baseline: LSTM (flattened features as sequence) =====
            # Treat features as single-step sequence
            X_train_lstm = torch.FloatTensor(X_train_all).unsqueeze(1).to(device)
            X_val_lstm = torch.FloatTensor(X_val_all).unsqueeze(1).to(device)
            X_test_lstm = torch.FloatTensor(X_test_all).unsqueeze(1).to(device)
            
            lstm_net = LSTMBaseline(X_all.shape[1], hidden_dim=64, num_layers=1, dropout=0.3).to(device)
            lstm_opt = torch.optim.Adam(lstm_net.parameters(), lr=0.001)
            lstm_criterion = nn.BCEWithLogitsLoss()
            
            y_train_t = torch.FloatTensor(y_train).to(device)
            y_val_t = torch.FloatTensor(y_val).to(device)
            y_test_t = torch.FloatTensor(y_test).to(device)
            
            best_lstm_auc = 0
            best_lstm_state = None
            for epoch in range(50):
                lstm_net.train()
                lstm_opt.zero_grad()
                out = lstm_net(X_train_lstm)
                loss = lstm_criterion(out, y_train_t)
                loss.backward()
                lstm_opt.step()
                
                lstm_net.eval()
                with torch.no_grad():
                    val_p = torch.sigmoid(lstm_net(X_val_lstm)).cpu().numpy()
                    val_a = roc_auc_score(y_val, val_p)
                    if val_a > best_lstm_auc:
                        best_lstm_auc = val_a
                        best_lstm_state = {k: v.cpu().clone() for k, v in lstm_net.state_dict().items()}
            
            if best_lstm_state:
                lstm_net.load_state_dict(best_lstm_state)
            lstm_net.to(device)
            lstm_net.eval()
            with torch.no_grad():
                lstm_probs = torch.sigmoid(lstm_net(X_test_lstm)).cpu().numpy()
            lstm_pred = (lstm_probs >= 0.5).astype(int)
            lstm_metrics = compute_metrics(y_test, lstm_pred, lstm_probs)
            lstm_metrics.update({'model': 'LSTM', 'time_point': time_point, 'seed': seed})
            all_results.append(lstm_metrics)
            print(f"LSTM: Acc={lstm_metrics['accuracy']:.4f}, F1={lstm_metrics['f1']:.4f}, AUC={lstm_metrics['auc_roc']:.4f}")
            
            # ===== Proposed: Multi-Source Fusion Network =====
            t_train = torch.LongTensor([t_idx] * len(y_train)).to(device)
            t_val = torch.LongTensor([t_idx] * len(y_val)).to(device)
            t_test = torch.LongTensor([t_idx] * len(y_test)).to(device)
            
            train_dataset = TensorDataset(
                torch.FloatTensor(X_train_demo), torch.FloatTensor(X_train_assess),
                torch.FloatTensor(X_train_vle), t_train, torch.FloatTensor(y_train))
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val_demo), torch.FloatTensor(X_val_assess),
                torch.FloatTensor(X_val_vle), t_val, torch.FloatTensor(y_val))
            test_dataset = TensorDataset(
                torch.FloatTensor(X_test_demo), torch.FloatTensor(X_test_assess),
                torch.FloatTensor(X_test_vle), t_test, torch.FloatTensor(y_test))
            
            train_loader = DataLoader(train_dataset, batch_size=FUSION_BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=FUSION_BATCH_SIZE)
            test_loader = DataLoader(test_dataset, batch_size=FUSION_BATCH_SIZE)
            
            fusion_model = MultiSourceFusionNetwork(
                demo_dim, assess_dim, vle_dim,
                hidden_dim=FUSION_HIDDEN_DIM, num_layers=FUSION_NUM_LAYERS,
                dropout=FUSION_DROPOUT, num_heads=4).to(device)
            
            fusion_model = train_fusion_model(
                fusion_model, train_loader, val_loader,
                epochs=FUSION_EPOCHS, patience=FUSION_PATIENCE, lr=FUSION_LEARNING_RATE)
            
            fusion_metrics = evaluate_fusion(fusion_model, test_loader)
            fusion_metrics.update({'model': 'MSFN', 'time_point': time_point, 'seed': seed})
            all_results.append(fusion_metrics)
            print(f"MSFN: Acc={fusion_metrics['accuracy']:.4f}, F1={fusion_metrics['f1']:.4f}, AUC={fusion_metrics['auc_roc']:.4f}")
            
            # Save model checkpoint
            torch.save(fusion_model.state_dict(), 
                      os.path.join(CHECKPOINT_DIR, f'model_{time_point}_seed{seed}.pth'))
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(RESULTS_DIR, 'main_results.csv'), index=False)
    print(f"\nResults saved to {os.path.join(RESULTS_DIR, 'main_results.csv')}")
    
    return results_df

if __name__ == '__main__':
    results = run_experiments()
