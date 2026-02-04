import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping
from src.config import *
from src import preprocessing, model

def train_pipeline():
    print(">>> 1. Generating Data...")
    df = preprocessing.generate_server_data(TOTAL_POINTS)
    train_df = df.iloc[:TRAIN_SPLIT_INDEX] # Healthy data
    
    print(">>> 2. Preprocessing Training Data...")
    X_train_seq = preprocessing.preprocess_data(train_df, TRAIN_SPLIT_INDEX, is_training=True)
    print(f"Training Data Shape: {X_train_seq.shape}")

    print(">>> 3. Building Model...")
    autoencoder = model.build_lstm_autoencoder((X_train_seq.shape[1], X_train_seq.shape[2]))
    autoencoder.summary()

    print(">>> 4. Training...")
    history = autoencoder.fit(
        X_train_seq, X_train_seq,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
        verbose=1
    )

    # Save Model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    autoencoder.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # Plot Training History
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Training Convergence')
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, 'figures', 'training_loss.png'))

if __name__ == "__main__":
    train_pipeline()