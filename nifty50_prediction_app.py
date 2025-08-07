import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import plotly.graph_objs as go
from datetime import timedelta
import ta

# Setting page configuration for Streamlit
st.set_page_config(page_title="NIFTY50 Stock Price Prediction", layout="wide")

# Function to load and preprocess data
@st.cache_data
def load_data():
    # Assuming CSV is available locally; in practice, load from file or URL
    df = pd.read_csv('nifty50_historical_cleaned.csv')
    
    # Convert to datetime
    df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']])
    df = df.sort_values('Date')
    
    # Feature engineering
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['RSI'] = ta.momentum.RSIIndicator(df['Close'], window=14).rsi()
    df['Lag1'] = df['Close'].shift(1)
    df['Lag2'] = df['Close'].shift(2)
    df = df.dropna()
    
    return df

# Function to prepare LSTM data
def prepare_lstm_data(data, feature_cols, target_col, seq_length=60):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data[feature_cols + [target_col]])
    
    X, y = [], []
    for i in range(seq_length, len(scaled_data)):
        X.append(scaled_data[i-seq_length:i, :-1])
        y.append(scaled_data[i, -1])
    
    X = np.array(X)
    y = np.array(y)
    
    # Split data
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    return X_train, X_test, y_train, y_test, scaler

# Function to build and train LSTM model
@st.cache_resource
def train_lstm_model(X_train, y_train, seq_length, n_features):
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(seq_length, n_features)),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)
    return model

# Function to train XGBoost model
@st.cache_resource
def train_xgboost_model(X_train, y_train):
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
    model.fit(X_train, y_train)
    return model

# Function to make hybrid predictions
def hybrid_predict(lstm_model, xgb_model, X_lstm, X_xgb, scaler, weight_lstm=0.6):
    lstm_pred = lstm_model.predict(X_lstm, verbose=0)
    xgb_pred = xgb_model.predict(X_xgb)
    
    # Combine predictions
    hybrid_pred = weight_lstm * lstm_pred + (1 - weight_lstm) * xgb_pred
    
    # Inverse transform predictions
    dummy_array = np.zeros((len(hybrid_pred), len(scaler.feature_names_in_)))
    dummy_array[:, -1] = hybrid_pred.flatten()
    hybrid_pred = scaler.inverse_transform(dummy_array)[:, -1]
    
    return hybrid_pred

# Streamlit app
def main():
    st.title("NIFTY50 Stock Price Prediction")
    st.write("This app predicts the next day's closing price of NIFTY50 using a hybrid LSTM and XGBoost model.")

    # Load data
    df = load_data()
    
    # Display historical data
    st.subheader("Historical NIFTY50 Data")
    st.dataframe(df[['Date', 'Open', 'High', 'Low', 'Close', 'MA5', 'MA20', 'RSI']].tail())
    
    # Plot historical closing prices
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], mode='lines', name='Close Price'))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['MA5'], mode='lines', name='5-Day MA'))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['MA20'], mode='lines', name='20-Day MA'))
    fig.update_layout(title='NIFTY50 Closing Prices', xaxis_title='Date', yaxis_title='Price')
    st.plotly_chart(fig, use_container_width=True)
    
    # Prepare data for models
    feature_cols = ['Open', 'High', 'Low', 'MA5', 'MA20', 'RSI', 'Lag1', 'Lag2']
    target_col = 'Close'
    seq_length = 60
    
    X_lstm_train, X_lstm_test, y_train, y_test, scaler = prepare_lstm_data(df, feature_cols, target_col, seq_length)
    
    # Prepare XGBoost data
    X_xgb = df[feature_cols]
    y_xgb = df[target_col]
    train_size = int(0.8 * len(X_xgb))
    X_xgb_train, X_xgb_test = X_xgb[:train_size], X_xgb[train_size:]
    y_xgb_train, y_xgb_test = y_xgb[:train_size], y_xgb[train_size:]
    
    # Train models
    lstm_model = train_lstm_model(X_lstm_train, y_train, seq_length, len(feature_cols))
    xgb_model = train_xgboost_model(X_xgb_train, y_xgb_train)
    
    # Make predictions
    predictions = hybrid_predict(lstm_model, xgb_model, X_lstm_test, X_xgb_test, scaler)
    
    # Calculate RMSE
    dummy_array = np.zeros((len(y_test), len(feature_cols) + 1))
    dummy_array[:, -1] = y_test
    y_test_inverse = scaler.inverse_transform(dummy_array)[:, -1]
    rmse = np.sqrt(mean_squared_error(y_test_inverse, predictions))
    st.write(f"Root Mean Squared Error on Test Set: {rmse:.2f}")
    
    # Plot actual vs predicted
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'].iloc[train_size+seq_length:], y=y_test_inverse, mode='lines', name='Actual'))
    fig.add_trace(go.Scatter(x=df['Date'].iloc[train_size+seq_length:], y=predictions, mode='lines', name='Predicted'))
    fig.update_layout(title='Actual vs Predicted NIFTY50 Closing Prices', xaxis_title='Date', yaxis_title='Price')
    st.plotly_chart(fig, use_container_width=True)
    
    # Predict next day's price
    st.subheader("Next Day Prediction")
    last_sequence = scaler.transform(df[feature_cols + [target_col]].tail(seq_length).values)
    last_lstm_input = last_sequence[None, :, :-1]
    last_xgb_input = df[feature_cols].tail(1)
    
    next_pred = hybrid_predict(lstm_model, xgb_model, last_lstm_input, last_xgb_input, scaler)
    last_date = df['Date'].iloc[-1]
    next_date = last_date + timedelta(days=1)
    st.write(f"Predicted closing price for {next_date.date()}: {next_pred[0]:.2f}")

if __name__ == "__main__":
    main()