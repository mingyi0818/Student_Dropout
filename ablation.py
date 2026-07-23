"""
Ablation study and sensitivity analysis.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy import stats
import json
import warnings
warnings.filterwarnings('ignore')

from config import *
from models import MultiSourceFusionNetwork
from train import load_dataset, compute_metrics, train_fusion_model, evaluate_fusion

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =================== Ablation Study ===================

def run_ablation():
    results = []
    time_point = 'week12'  # Use week12 for ablation
    t_idx = TIME_POINTS.index(time_point)
    
    X_demo, X_assess, X_vle, y, ids, _, _, _ = load_dataset(time_point)
    
    for seed in RANDOM_SEEDS:
        print(f"\nAblation Seed {seed}")
        
        # Full data split
        indices = np.arange(len(y))
        idx_train, idx_test = train_test_split(
            indices, test_size=TEST_SIZE, random_state=seed, stratify=y)
        idx_train, idx_val = train_test_split(
            idx_train, test_size=VAL_SIZE/(1-TEST_SIZE), random_state=seed, stratify=y[idx_train])
        
        X_demo_train, X_demo_val, X_demo_test = X_demo[idx_train], X_demo[idx_val], X_demo[idx_test]
        X_assess_train, X_assess_val, X_assess_test = X_assess[idx_train], X_assess[idx_val], X_assess[idx_test]
        X_vle_train, X_vle_val, X_vle_test = X_vle[idx_train], X_vle[idx_val], X_vle[idx_test]
        y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
        
        # Scale
        scaler_demo = StandardScaler()
        X_demo_train_s = scaler_demo.fit_transform(X_demo_train)
        X_demo_val_s = scaler_demo.transform(X_demo_val)
        X_demo_test_s = scaler_demo.transform(X_demo_test)
        
        scaler_assess = StandardScaler()
        X_assess_train_s = scaler_assess.fit_transform(X_assess_train)
        X_assess_val_s = scaler_assess.transform(X_assess_val)
        X_assess_test_s = scaler_assess.transform(X_assess_test)
        
        scaler_vle = StandardScaler()
        X_vle_train_s = scaler_vle.fit_transform(X_vle_train)
        X_vle_val_s = scaler_vle.transform(X_vle_val)
        X_vle_test_s = scaler_vle.transform(X_vle_test)
        
        configs = {
            'Full': (X_demo_train_s, X_assess_train_s, X_vle_train_s,
                     X_demo_val_s, X_assess_val_s, X_vle_val_s,
                     X_demo_test_s, X_assess_test_s, X_vle_test_s),
            'w/o Cross-Attn': 'no_cross',
            'w/o VLE': (X_demo_train_s, X_assess_train_s, np.zeros_like(X_vle_train_s),
                        X_demo_val_s, X_assess_val_s, np.zeros_like(X_vle_val_s),
                        X_demo_test_s, X_assess_test_s, np.zeros_like(X_vle_test_s)),
            'w/o Assess': (X_demo_train_s, np.zeros_like(X_assess_train_s), X_vle_train_s,
                           X_demo_val_s, np.zeros_like(X_assess_val_s), X_vle_val_s,
                           X_demo_test_s, np.zeros_like(X_assess_test_s), X_vle_test_s),
            'w/o Demo': (np.zeros_like(X_demo_train_s), X_assess_train_s, X_vle_train_s,
                         np.zeros_like(X_demo_val_s), X_assess_val_s, X_vle_val_s,
                         np.zeros_like(X_demo_test_s), X_assess_test_s, X_vle_test_s),
            'Demo Only': (X_demo_train_s, np.zeros_like(X_assess_train_s), np.zeros_like(X_vle_train_s),
                          X_demo_val_s, np.zeros_like(X_assess_val_s), np.zeros_like(X_vle_val_s),
                          X_demo_test_s, np.zeros_like(X_assess_test_s), np.zeros_like(X_vle_test_s)),
            'Assess Only': (np.zeros_like(X_demo_train_s), X_assess_train_s, np.zeros_like(X_vle_train_s),
                            np.zeros_like(X_demo_val_s), X_assess_val_s, np.zeros_like(X_vle_val_s),
                            np.zeros_like(X_demo_test_s), X_assess_test_s, np.zeros_like(X_vle_test_s)),
            'VLE Only': (np.zeros_like(X_demo_train_s), np.zeros_like(X_assess_train_s), X_vle_train_s,
                         np.zeros_like(X_demo_val_s), np.zeros_like(X_assess_val_s), X_vle_val_s,
                         np.zeros_like(X_demo_test_s), np.zeros_like(X_assess_test_s), X_vle_test_s),
        }
        
        for config_name, data in configs.items():
            if config_name == 'w/o Cross-Attn':
                continue  # Handled separately
            
            d_tr, a_tr, v_tr, d_val, a_val, v_val, d_te, a_te, v_te = data
            
            t_train = torch.LongTensor([t_idx] * len(y_train)).to(device)
            t_val = torch.LongTensor([t_idx] * len(y_val)).to(device)
            t_test = torch.LongTensor([t_idx] * len(y_test)).to(device)
            
            train_ds = TensorDataset(torch.FloatTensor(d_tr), torch.FloatTensor(a_tr),
                                     torch.FloatTensor(v_tr), t_train, torch.FloatTensor(y_train))
            val_ds = TensorDataset(torch.FloatTensor(d_val), torch.FloatTensor(a_val),
                                   torch.FloatTensor(v_val), t_val, torch.FloatTensor(y_val))
            test_ds = TensorDataset(torch.FloatTensor(d_te), torch.FloatTensor(a_te),
                                    torch.FloatTensor(v_te), t_test, torch.FloatTensor(y_test))
            
            train_loader = DataLoader(train_ds, batch_size=FUSION_BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=FUSION_BATCH_SIZE)
            test_loader = DataLoader(test_ds, batch_size=FUSION_BATCH_SIZE)
            
            model = MultiSourceFusionNetwork(
                d_tr.shape[1], a_tr.shape[1], v_tr.shape[1],
                hidden_dim=FUSION_HIDDEN_DIM, num_layers=FUSION_NUM_LAYERS,
                dropout=FUSION_DROPOUT, num_heads=4).to(device)
            
            model = train_fusion_model(model, train_loader, val_loader, epochs=50, patience=10, lr=0.001)
            metrics = evaluate_fusion(model, test_loader)
            metrics.update({'config': config_name, 'seed': seed})
            results.append(metrics)
            print(f"  {config_name}: Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}, AUC={metrics['auc_roc']:.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, 'ablation_results.csv'), index=False)
    print(f"\nAblation results saved to {os.path.join(RESULTS_DIR, 'ablation_results.csv')}")
    return df

# =================== Hyperparameter Sensitivity ===================

def run_sensitivity():
    results = []
    time_point = 'week12'
    t_idx = TIME_POINTS.index(time_point)
    
    X_demo, X_assess, X_vle, y, _, _, _, _ = load_dataset(time_point)
    
    # Single split for sensitivity
    indices = np.arange(len(y))
    idx_train, idx_test = train_test_split(
        indices, test_size=TEST_SIZE, random_state=42, stratify=y)
    idx_train, idx_val = train_test_split(
        idx_train, test_size=VAL_SIZE/(1-TEST_SIZE), random_state=42, stratify=y[idx_train])
    
    X_demo_train, X_demo_val, X_demo_test = X_demo[idx_train], X_demo[idx_val], X_demo[idx_test]
    X_assess_train, X_assess_val, X_assess_test = X_assess[idx_train], X_assess[idx_val], X_assess[idx_test]
    X_vle_train, X_vle_val, X_vle_test = X_vle[idx_train], X_vle[idx_val], X_vle[idx_test]
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    
    # Scale
    for scaler_cls in [StandardScaler]:
        scaler_demo = scaler_cls()
        d_tr = scaler_demo.fit_transform(X_demo_train)
        d_val = scaler_demo.transform(X_demo_val)
        d_te = scaler_demo.transform(X_demo_test)
        
        scaler_a = scaler_cls()
        a_tr = scaler_a.fit_transform(X_assess_train)
        a_val = scaler_a.transform(X_assess_val)
        a_te = scaler_a.transform(X_assess_test)
        
        scaler_v = scaler_cls()
        v_tr = scaler_v.fit_transform(X_vle_train)
        v_val = scaler_v.transform(X_vle_val)
        v_te = scaler_v.transform(X_vle_test)
    
    # Parameter grids
    param_configs = {
        'hidden_dim': [64, 128, 256],
        'dropout': [0.1, 0.2, 0.3, 0.5],
        'learning_rate': [0.0001, 0.0005, 0.001, 0.005, 0.01],
        'num_layers': [1, 2, 3],
    }
    
    t_train = torch.LongTensor([t_idx] * len(y_train)).to(device)
    t_val = torch.LongTensor([t_idx] * len(y_val)).to(device)
    t_test = torch.LongTensor([t_idx] * len(y_test)).to(device)
    
    for param_name, values in param_configs.items():
        print(f"\nSensitivity: {param_name}")
        for val in values:
            kwargs = {
                'hidden_dim': FUSION_HIDDEN_DIM,
                'dropout': FUSION_DROPOUT,
                'num_layers': FUSION_NUM_LAYERS,
            }
            lr = FUSION_LEARNING_RATE
            
            if param_name == 'learning_rate':
                lr = val
            else:
                kwargs[param_name] = val
            
            train_ds = TensorDataset(torch.FloatTensor(d_tr), torch.FloatTensor(a_tr),
                                     torch.FloatTensor(v_tr), t_train, torch.FloatTensor(y_train))
            val_ds = TensorDataset(torch.FloatTensor(d_val), torch.FloatTensor(a_val),
                                   torch.FloatTensor(v_val), t_val, torch.FloatTensor(y_val))
            test_ds = TensorDataset(torch.FloatTensor(d_te), torch.FloatTensor(a_te),
                                    torch.FloatTensor(v_te), t_test, torch.FloatTensor(y_test))
            
            train_loader = DataLoader(train_ds, batch_size=FUSION_BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=FUSION_BATCH_SIZE)
            test_loader = DataLoader(test_ds, batch_size=FUSION_BATCH_SIZE)
            
            model = MultiSourceFusionNetwork(
                d_tr.shape[1], a_tr.shape[1], v_tr.shape[1],
                hidden_dim=kwargs['hidden_dim'], num_layers=kwargs['num_layers'],
                dropout=kwargs['dropout'], num_heads=4).to(device)
            
            model = train_fusion_model(model, train_loader, val_loader, epochs=50, patience=10, lr=lr)
            metrics = evaluate_fusion(model, test_loader)
            metrics.update({'param': param_name, 'value': val})
            results.append(metrics)
            print(f"  {param_name}={val}: Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}, AUC={metrics['auc_roc']:.4f}")
    
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, 'sensitivity_results.csv'), index=False)
    print(f"\nSensitivity results saved to {os.path.join(RESULTS_DIR, 'sensitivity_results.csv')}")
    return df

if __name__ == '__main__':
    run_ablation()
    run_sensitivity()
