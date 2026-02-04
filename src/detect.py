import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from src.config import *
from src import preprocessing

def detect_pipeline():
    print(">>> 1. Loading Model & Data...")
    # compile=False avoids the 'mse' deserialization error
    # We don't need the optimizer/loss for prediction, only for training.
    model = load_model(MODEL_PATH, compile=False)
    
    # Generate full dataset again, but slice the test part
    df = preprocessing.generate_server_data(TOTAL_POINTS)
    test_df = df.iloc[TRAIN_SPLIT_INDEX:] 
    
    print(">>> 2. Preprocessing Test Data...")
    # Note: is_training=False uses the saved scaler
    X_test_seq = preprocessing.preprocess_data(test_df, TRAIN_SPLIT_INDEX, is_training=False)
    
    print(">>> 3. Predicting & Calculating Error...")
    X_pred = model.predict(X_test_seq)
    
    # Calculate Mean Absolute Error (MAE) per time step
    mae_loss = np.mean(np.abs(X_pred - X_test_seq), axis=1)
    # Average over features to get a single score per row
    mae_loss = np.mean(mae_loss, axis=1)
    
    # Create Results DataFrame
    # Note: Sequences shorten data by TIME_STEPS, so we align indices
    results_df = test_df.iloc[TIME_STEPS:].copy()
    results_df['loss'] = mae_loss
    
    # Define Threshold (Fixed for demo, or statistical)
    THRESHOLD = 0.25
    results_df['threshold'] = THRESHOLD
    results_df['is_anomaly'] = results_df['loss'] > results_df['threshold']
    
    print(f"Anomalies Detected: {results_df['is_anomaly'].sum()}")
    
    # Save Metrics
    results_df.to_csv(os.path.join(RESULTS_DIR, 'metrics', 'anomaly_results.csv'), index=False)
    
    return results_df, THRESHOLD

def plot_anomalies(results_df, threshold):
    plt.figure(figsize=(12, 6))
    plt.plot(results_df['time'], results_df['loss'], label='Reconstruction Error', color='blue')
    plt.axhline(y=threshold, color='r', linestyle='--', label='Threshold')
    
    anomalies = results_df[results_df['is_anomaly'] == True]
    plt.scatter(anomalies['time'], anomalies['loss'], color='red', label='Detected Anomaly', zorder=5)
    
    plt.title('Anomaly Detection: Reconstruction Error')
    plt.xlabel('Time Step')
    plt.ylabel('Loss (MAE)')
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'anomaly_detection.png'))
    print("Plot saved to results/figures/anomaly_detection.png")

if __name__ == "__main__":
    df_res, thresh = detect_pipeline()
    plot_anomalies(df_res, thresh)