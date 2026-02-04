from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed

def build_lstm_autoencoder(input_shape):
    """
    Architecture:
    Input -> Encoder (LSTM) -> Bottleneck -> Decoder (LSTM) -> Output
    """
    model = Sequential([
        # Encoder
        LSTM(64, activation='relu', input_shape=input_shape, return_sequences=True),
        LSTM(32, activation='relu', return_sequences=False),
        
        # Bottleneck (Compressed representation)
        RepeatVector(input_shape[0]),
        
        # Decoder
        LSTM(32, activation='relu', return_sequences=True),
        LSTM(64, activation='relu', return_sequences=True),
        
        # Output Reconstruction
        TimeDistributed(Dense(input_shape[1]))
    ])
    
    model.compile(optimizer='adam', loss='mse')
    return model