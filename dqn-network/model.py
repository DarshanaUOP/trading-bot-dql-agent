from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

def create_model(input_dim, output_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.2),
        Dense(64, activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.2),
        Dense(output_dim, activation='linear')  # no regularization on output layer
    ])
    model.compile(loss='mse', optimizer=Adam(learning_rate=0.001))
    return model