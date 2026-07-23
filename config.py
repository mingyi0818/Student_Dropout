"""Configuration file for experiments."""
import os

# Paths
BASE_DIR = r"d:\ResearchPaperPrepare\12_Student_Dropout"
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "tables")
PLOTS_DIR = os.path.join(BASE_DIR, "results", "plots")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Dataset settings
TIME_POINTS = ['week4', 'week8', 'week12', 'week16']
CUTOFF_DAYS = [30, 60, 90, 120]

# Model hyperparameters
RANDOM_SEEDS = [42, 123, 456, 789, 2024]
TEST_SIZE = 0.2
VAL_SIZE = 0.1

# Baseline hyperparameters
LR_C = [0.01, 0.1, 1.0, 10.0]
RF_N_ESTIMATORS = [100, 200, 300]
RF_MAX_DEPTH = [5, 10, 20, None]
XGB_MAX_DEPTH = [3, 5, 7]
XGB_LEARNING_RATE = [0.01, 0.05, 0.1]
XGB_N_ESTIMATORS = [100, 200]
LGB_MAX_DEPTH = [3, 5, 7]
LGB_LEARNING_RATE = [0.01, 0.05, 0.1]
LGB_N_ESTIMATORS = [100, 200]

# Proposed model hyperparameters
FUSION_HIDDEN_DIM = 128
FUSION_NUM_LAYERS = 2
FUSION_DROPOUT = 0.3
FUSION_LEARNING_RATE = 0.001
FUSION_BATCH_SIZE = 256
FUSION_EPOCHS = 100
FUSION_PATIENCE = 15

# Early warning thresholds
EARLY_WARNING_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
