import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================
# 1. DATA GENERATION (Simulating Kaggle Data)
# ==========================================
def generate_server_data(n_points=5000):
    np.random.seed(42)
    time = np.arange(n_points)
    
    # 1. CPU Usage: Follows a daily sine wave pattern + noise
    cpu = 30 + 20 * np.sin(time / 50) + np.random.normal(0, 2, n_points)
    
    # 2. Memory Usage: Gradual increase then reset (simulating garbage collection)
    memory = 40 + (time % 1000) / 50 + np.random.normal(0, 1, n_points)
    
    # 3. Latency: Correlated with CPU typically
    latency = 20 + cpu * 0.5 + np.random.normal(0, 2, n_points)
    
    data = pd.DataFrame({'time': time, 'cpu': cpu, 'memory': memory, 'latency': latency})
    
    # --- INJECTING "SILENT FAILURES" (Anomalies) ---
    # Scenario 1: Deadlock (CPU drops, Latency spikes) - Hard to catch with simple rules
    data.loc[4000:4150, 'cpu'] = 5  # CPU goes idle
    data.loc[4000:4150, 'latency'] = 150 + np.random.normal(0, 5, 150) # Latency explodes
    
    # Scenario 2: Memory Leak (Memory spikes, CPU normal)
    data.loc[2000:2100, 'memory'] = 95 + np.random.normal(0, 1, 100)
    
    return data

print("Generating AIOps Dataset...")
df = generate_server_data()
train_data = df.iloc[:3500] # Healthy data mostly
test_data = df.iloc[3500:]  # Contains the "Silent Failure" deadlock

# ==========================================
# 2. PREPROCESSING
# ==========================================
scaler = MinMaxScaler()
X_train = scaler.fit_transform(train_data[['cpu', 'memory', 'latency']])
X_test = scaler.transform(test_data[['cpu', 'memory', 'latency']])

def create_sequences(X, time_steps=30):
    Xs = []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
    return np.array(Xs)

TIME_STEPS = 30
X_train_seq = create_sequences(X_train, TIME_STEPS)
X_test_seq = create_sequences(X_test, TIME_STEPS)

print(f"Training Shape: {X_train_seq.shape}")

# ==========================================
# 3. BUILD LSTM AUTOENCODER
# ==========================================
# The model tries to compress the data and recreate it. 
# If it fails to recreate it (high error), it's an anomaly.

model = Sequential([
    LSTM(64, activation='relu', input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]), return_sequences=True),
    LSTM(32, activation='relu', return_sequences=False),
    RepeatVector(X_train_seq.shape[1]),
    LSTM(32, activation='relu', return_sequences=True),
    LSTM(64, activation='relu', return_sequences=True),
    TimeDistributed(Dense(X_train_seq.shape[2]))
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# Train
history = model.fit(
    X_train_seq, X_train_seq,
    epochs=15, # Increase to 50 for better results
    batch_size=32,
    validation_split=0.1,
    callbacks=[EarlyStopping(monitor='val_loss', patience=3)],
    verbose=1
)

# ==========================================
# 4. DETECT ANOMALIES
# ==========================================
# Calculate Reconstruction Error (MAE)
X_test_pred = model.predict(X_test_seq)
test_mae_loss = np.mean(np.abs(X_test_pred - X_test_seq), axis=1)
test_mae_loss = np.mean(test_mae_loss, axis=1) # Average over features

# Define Threshold (e.g., 2 standard deviations above mean of training loss)
# For this demo, we can eyeball it or use statistical method
THRESHOLD = 0.25 

test_score_df = pd.DataFrame(test_data[TIME_STEPS:])
test_score_df['loss'] = test_mae_loss
test_score_df['threshold'] = THRESHOLD
test_score_df['anomaly'] = test_score_df['loss'] > test_score_df['threshold']

# ==========================================
# 5. VISUALIZATION (FIGURES FOR PAPER)
# ==========================================
plt.figure(figsize=(12, 6))

# Plot 1: The Training Loss (Proof of Learning)
plt.subplot(2, 1, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Fig 1: Model Training Convergence')

# Plot 2: Anomaly Detection
plt.subplot(2, 1, 2)
plt.plot(test_score_df['time'], test_score_df['loss'], label='Reconstruction Error', color='blue')
plt.axhline(y=THRESHOLD, color='r', linestyle='--', label='Threshold')
# Highlight Anomalies
anomalies = test_score_df[test_score_df['anomaly'] == True]
plt.scatter(anomalies['time'], anomalies['loss'], color='red', label='Detected Anomaly')
plt.title('Fig 2: Detecting Silent Failures (Reconstruction Error)')
plt.legend()

plt.tight_layout()
plt.savefig('research_results.png')
plt.show()

print(f"Number of anomalies detected: {len(anomalies)}")