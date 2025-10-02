# ===== 1. Import thư viện =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
import pmdarima as pm
import warnings
warnings.filterwarnings("ignore")

# LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ===== 2. Nạp dữ liệu BTC =====
import yfinance as yf
df = yf.download('BTC-USD', start='2020-01-01', end='2025-08-13')
df = df[['Close']].dropna()
df.rename(columns={'Close':'Price'}, inplace=True)
df_reset = df.reset_index()  # Date từ index thành cột

# ===== 3. Thống kê & trực quan dữ liệu =====
print("5 dòng đầu tiên:")
print(df.head())
print("5 dòng cuối:")
print(df.tail())
print("\nThống kê mô tả:")
print(df.describe())
print("\nThông tin dữ liệu:")
print(df.info())

plt.figure(figsize=(12,6))
plt.plot(df['Price'])
plt.title("Giá Bitcoin theo thời gian (Original)")
plt.ylabel("USD")
plt.grid(True)
plt.show()

# ===== 4. Kiểm tra tính dừng =====
def adf_test(series):
    result = adfuller(series)
    print(f"ADF Statistic: {result[0]}")
    print(f"p-value: {result[1]}")
    if result[1] < 0.05:
        print("==> Chuỗi dừng")
    else:
        print("==> Chuỗi không dừng")

print("\nADF test cho chuỗi gốc:")
adf_test(df['Price'])

df_diff = df['Price'].diff().dropna()
print("\nADF test cho chuỗi sai phân bậc 1:")
adf_test(df_diff)

# ===== 5. ACF & PACF =====
fig, axes = plt.subplots(1, 2, figsize=(15,4))
plot_acf(df_diff, ax=axes[0])
plot_pacf(df_diff, ax=axes[1])
plt.show()

# ===== 6. ARIMA =====
print("\n==> ARIMA Model")
model_auto = pm.auto_arima(df['Price'], seasonal=False, stepwise=True, suppress_warnings=True)
print(model_auto.summary())

best_order = model_auto.order
arima_model = ARIMA(df['Price'], order=best_order)
arima_fit = arima_model.fit()
print(arima_fit.summary())

# Residuals ARIMA
residuals = arima_fit.resid
sns.histplot(residuals, kde=True)
plt.title("ARIMA Residuals Distribution")
plt.show()

# Forecast 30 ngày ARIMA
arima_forecast = arima_fit.get_forecast(steps=30)
arima_forecast_df = arima_forecast.conf_int()
arima_forecast_df['Forecast'] = arima_forecast.predicted_mean
arima_forecast_df.index = pd.date_range(start=df.index[-1]+pd.Timedelta(days=1), periods=30)

plt.figure(figsize=(12,6))
plt.plot(df['Price'], label='Thực tế')
plt.plot(arima_forecast_df['Forecast'], label='ARIMA Forecast', color='red')
plt.fill_between(arima_forecast_df.index,
                 arima_forecast_df.iloc[:,0],
                 arima_forecast_df.iloc[:,1],
                 color='pink', alpha=0.3)
plt.title("ARIMA Model Forecast - 30 ngày tới")
plt.legend()
plt.grid(True)
plt.show()

# ===== 7. LSTM =====
print("\n==> LSTM Model")
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[['Price']])

def create_dataset(dataset, time_step=30):
    X, Y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        Y.append(dataset[i, 0])
    return np.array(X), np.array(Y)

time_step = 30
X, Y = create_dataset(scaled_data, time_step)
X = X.reshape(X.shape[0], X.shape[1], 1)

lstm_model = Sequential()
lstm_model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)))
lstm_model.add(LSTM(50))
lstm_model.add(Dense(1))
lstm_model.compile(loss='mean_squared_error', optimizer='adam')

lstm_model.fit(X, Y, epochs=10, batch_size=32, verbose=1)

# Forecast 30 ngày LSTM - sửa lỗi dimension
temp_input = scaled_data[-time_step:].reshape(1, time_step, 1)
lstm_forecast = []

for _ in range(30):
    pred = lstm_model.predict(temp_input, verbose=0)  # shape (1,1)
    lstm_forecast.append(pred[0,0])
    pred_reshaped = pred.reshape(1,1,1)  # reshape đúng 3 chiều
    temp_input = np.append(temp_input[:,1:,:], pred_reshaped, axis=1)

lstm_forecast = scaler.inverse_transform(np.array(lstm_forecast).reshape(-1,1))
lstm_forecast_index = pd.date_range(start=df.index[-1]+pd.Timedelta(days=1), periods=30)

plt.figure(figsize=(12,6))
plt.plot(df['Price'], label='Thực tế')
plt.plot(lstm_forecast_index, lstm_forecast, label='LSTM Forecast', color='green')
plt.title("LSTM Model Forecast - 30 ngày tới")
plt.legend()
plt.grid(True)
plt.show()

# ===== 8. Prophet =====
print("\n==> Prophet Model")
df_reset.columns = ['Date', 'Price']

# Tạo dataframe cho Prophet
df_prophet = df_reset.rename(columns={
    'Date': 'ds',
    'Price': 'y'
})

# Chuyển kiểu dữ liệu
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], errors='coerce')
df_prophet['y'] = pd.to_numeric(df_prophet['y'], errors='coerce')

# Xóa NaN
df_prophet = df_prophet.dropna(subset=['ds', 'y'])

# Fit mô hình Prophet
prophet_model = Prophet(daily_seasonality=True)
prophet_model.fit(df_prophet)

# Future 30 ngày
future = prophet_model.make_future_dataframe(periods=30)
forecast_prophet = prophet_model.predict(future)

# Lấy dự báo 30 ngày tới
prophet_forecast_30 = forecast_prophet[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(30)

# Vẽ kết quả
plt.figure(figsize=(12,6))
plt.plot(df_prophet['ds'], df_prophet['y'], label='Thực tế')
plt.plot(prophet_forecast_30['ds'], prophet_forecast_30['yhat'], label='Prophet Forecast', color='orange')
plt.fill_between(prophet_forecast_30['ds'],
                 prophet_forecast_30['yhat_lower'],
                 prophet_forecast_30['yhat_upper'],
                 color='orange', alpha=0.3)
plt.title("Prophet Model Forecast - 30 ngày tới")
plt.legend()
plt.grid(True)
plt.show()

# ===== 9. Đánh giá mô hình =====
print("\n===== Đánh giá mô hình =====")
# ARIMA
arima_pred = arima_forecast_df['Forecast'].values
print("ARIMA Forecast 30 ngày:")
print(arima_pred)

# LSTM
print("\nLSTM Forecast 30 ngày:")
print(lstm_forecast.flatten())

# Prophet
print("\nProphet Forecast 30 ngày:")
print(prophet_forecast_30['yhat'].values)

# ===== 10. Đánh giá mô hình với tập test (chuẩn) =====
print("\n===== Đánh giá mô hình với tập test (chuẩn) =====")

def evaluate_forecast(true_values, predictions, name):
    true_values = np.array(true_values).flatten()
    predictions = np.array(predictions).flatten()
    
    mae = mean_absolute_error(true_values, predictions)
    rmse = np.sqrt(mean_squared_error(true_values, predictions))
    mape = np.mean(np.abs((true_values - predictions) / true_values)) * 100
    print(f"{name} - MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")

# Chia dữ liệu
train = df.iloc[:-30]
test = df.iloc[-30:]

# --- ARIMA ---
model_auto_test = pm.auto_arima(train['Price'], seasonal=False, stepwise=True, suppress_warnings=True)
best_order_test = model_auto_test.order
arima_model_test = ARIMA(train['Price'], order=best_order_test)
arima_fit_test = arima_model_test.fit()
arima_pred_test = arima_fit_test.forecast(steps=30)
evaluate_forecast(test['Price'], arima_pred_test, "ARIMA")

# --- LSTM ---
scaler_test = MinMaxScaler()
scaled_train = scaler_test.fit_transform(train[['Price']])

time_step = 30
X_train, y_train = [], []
for i in range(time_step, len(scaled_train)):
    X_train.append(scaled_train[i-time_step:i, 0])
    y_train.append(scaled_train[i, 0])
X_train, y_train = np.array(X_train), np.array(y_train)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

lstm_model_test = Sequential([
    LSTM(50, return_sequences=True, input_shape=(time_step,1)),
    LSTM(50),
    Dense(1)
])
lstm_model_test.compile(loss='mean_squared_error', optimizer='adam')
lstm_model_test.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

# Dự báo step-by-step cho 30 ngày test (không leakage)
lstm_input = scaled_train[-time_step:].reshape(1, time_step, 1)
lstm_pred_scaled = []
for _ in range(30):
    pred = lstm_model_test.predict(lstm_input, verbose=0)
    lstm_pred_scaled.append(pred[0,0])
    lstm_input = np.append(lstm_input[:,1:,:], pred.reshape(1,1,1), axis=1)

lstm_pred_test = scaler_test.inverse_transform(np.array(lstm_pred_scaled).reshape(-1,1))
evaluate_forecast(test['Price'], lstm_pred_test.flatten(), "LSTM")

# --- Prophet ---
df_prophet_train = train.reset_index()
df_prophet_train.columns = ['ds', 'y']  # Đặt tên chuẩn cho Prophet
df_prophet_train['ds'] = pd.to_datetime(df_prophet_train['ds'])
df_prophet_train['y'] = pd.to_numeric(df_prophet_train['y'], errors='coerce')
df_prophet_train.dropna(subset=['ds','y'], inplace=True)

prophet_model_test = Prophet(daily_seasonality=True)
prophet_model_test.fit(df_prophet_train)

# Tạo ngày tương lai (30 ngày sau train)
future_test = prophet_model_test.make_future_dataframe(periods=30)
forecast_prophet_test = prophet_model_test.predict(future_test).tail(30)
evaluate_forecast(test['Price'], forecast_prophet_test['yhat'], "Prophet")

# --- Vẽ so sánh ---
plt.figure(figsize=(12,6))
plt.plot(test.index, test['Price'], label="Thực tế", color='black')
plt.plot(test.index, arima_pred_test, label="ARIMA")
plt.plot(test.index, lstm_pred_test, label="LSTM")
plt.plot(test.index, forecast_prophet_test['yhat'].values, label="Prophet")
plt.legend()
plt.title("So sánh dự báo trên tập Test")
plt.grid(True)
plt.show()
