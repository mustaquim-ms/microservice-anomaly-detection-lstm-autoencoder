import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle
import os
from src.config import SCALER_PATH

def generate_server_data(n_points=5000):
    """Simulates CPU, Memory, and Latency data with anomalies."""
    np.random.seed(42)
    time = np.arange(n_points)
    
    # 1. Normal patterns
    cpu = 30 + 20 * np.sin(time / 50) + np.random.normal(0, 2, n_points)
    memory = 40 + (time % 1000) / 50 + np.random.normal(0, 1, n_points)
    latency = 20 + cpu * 0.5 + np.random.normal(0, 2, n_points)
    
    data = pd.DataFrame({'time': time, 'cpu': cpu, 'memory': memory, 'latency': latency})
    
    # 2. Inject Anomalies (Test set area)
    
    # Scenario 1: Deadlock
    # .loc is inclusive, so we calculate exact length needed
    deadlock_start, deadlock_end = 4000, 4150
    deadlock_len = len(data.loc[deadlock_start:deadlock_end]) # Should be 151
    
    data.loc[deadlock_start:deadlock_end, 'cpu'] = 5 
    data.loc[deadlock_start:deadlock_end, 'latency'] = 150 + np.random.normal(0, 5, deadlock_len)
    
    # Scenario 2: Memory Leak
    leak_start, leak_end = 2000, 2100
    leak_len = len(data.loc[leak_start:leak_end]) # Should be 101
    
    data.loc[leak_start:leak_end, 'memory'] = 95 + np.random.normal(0, 1, leak_len)
    
    return data

def create_sequences(X, time_steps=30):
    """Converts flat data into (samples, time_steps, features) for LSTM."""
    Xs = []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
    return np.array(Xs)

def preprocess_data(df, train_split_idx, is_training=True):
    """Scales data and splits into sequences."""
    data_subset = df[['cpu', 'memory', 'latency']].values
    
    if is_training:
        # Fit new scaler
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(data_subset)
        
        # Save scaler for later use in detection
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump(scaler, f)
    else:
        # Load existing scaler
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        X_scaled = scaler.transform(data_subset)

    return create_sequences(X_scaled)