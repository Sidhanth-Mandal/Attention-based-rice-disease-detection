"""
config.py — Central hyperparameter and path configuration.
"""
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset", "rice-leafs-disease-dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "validation")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
NUM_CLASSES = 6  # bacterial_leaf_blight, brown_spot, healthy,
                 # leaf_blast, leaf_scald, narrow_brown_spot
IMAGE_SIZE = 224

# ImageNet normalisation constants
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LR_STEP_SIZE = 7          # StepLR: decay every N epochs
LR_GAMMA = 0.1            # StepLR: decay factor
EARLY_STOP_PATIENCE = 7   # Stop if val-loss doesn't improve for N epochs
NUM_WORKERS = 4

# ---------------------------------------------------------------------------
# Models to benchmark
# ---------------------------------------------------------------------------
# Remove entries you don't want to run. 'ghostnet' requires `pip install timm`.
MODEL_NAMES = [
    "mobilenet_v2",
    "shufflenet_v2_x1_0",
    "efficientnet_b0",
    "ghostnet",
    "custom",
]

# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------
LATENCY_RUNS = 50   # number of forward passes to average for latency
