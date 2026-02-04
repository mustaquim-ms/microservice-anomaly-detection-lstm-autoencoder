import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODEL_PATH = os.path.join(RESULTS_DIR, 'models', 'lstm_autoencoder.h5')
SCALER_PATH = os.path.join(RESULTS_DIR, 'models', 'scaler.pkl')

# Hyperparameters
TIME_STEPS = 30
BATCH_SIZE = 32
EPOCHS = 20  # Increased slightly for better convergence
VAL_SPLIT = 0.1
LEARNING_RATE = 0.001

# Data Generation Settings
TOTAL_POINTS = 5000
TRAIN_SPLIT_INDEX = 3500