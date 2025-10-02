import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.metrics import r2_score

data = pd.read_csv('sunoco_lp_stock_prices.csv')
data = data[['Date','Close','Volume']]
data['Date'] = pd.to_datetime(data['Date'])
data.set_index('Date', inplace = True)

scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data[['Close', 'Volume']])

def create_sequences(data, window_size):
    X, y = [],[]
    for i in range(window_size, len(data)):
        X.append(data[i-window_size:i])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

#Chia dữ liệu thành tập huấn luyện và kiểm tra
window_size = 30
X, y = create_sequences(scaled_data, window_size=window_size)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

#Xây dựng mô hình LSTM
model = Sequential()
model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))  # Add Input layer
model.add(LSTM(units=50, return_sequences=True)) 
model.add(LSTM(units=50, return_sequences=False))
model.add(Dense(units=1))  # Dự đoán giá đóng cửa

#Biên dịch và huấn luyện mô hình
model.compile(optimizer ='adam', loss = 'mean_squared_error')
model.fit(X_train, y_train, epochs = 10, batch_size = 32)

# Dự đoán giá cổ phiếu
predicted_stock_price = model.predict(X_test)

# Đảo ngược chuẩn hóa dữ liệu để có giá trị thực
predicted_stock_price = scaler.inverse_transform(np.hstack((predicted_stock_price, 
                                                            np.zeros((predicted_stock_price.shape[0], 1)))))
y_test_rescaled = scaler.inverse_transform(np.hstack((y_test.reshape(-1, 1), 
                                                      np.zeros((y_test.shape[0], 1)))))

# Đánh giá mô hình
mse = mean_squared_error(y_test_rescaled[:, 0], predicted_stock_price[:, 0])
rmse = np.sqrt(mse)
mape = mean_absolute_percentage_error(y_test_rescaled[:, 0], predicted_stock_price[:, 0])
r2 = r2_score(y_test_rescaled[:, 0], predicted_stock_price[:, 0])

print(f'Mean Squared Error (MSE): {mse}')
print(f'Root Mean Squared Error (RMSE): {rmse}')
print(f'Mean Absolute Percentage Error (MAPE): {mape}%')
print(f'R-squared (R²): {r2}')

plt.figure(figsize=(10,6))
plt.plot(y_test_rescaled[:, 0], color='blue', label='Giá cổ phiếu thực tế')
plt.plot(predicted_stock_price[:, 0], color='red', label='Giá cổ phiếu dự đoán')
plt.title('Stock Price Prediction (Real vs Predicted)')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.legend()
plt.show()

error = y_test_rescaled[:, 0] - predicted_stock_price[:, 0]
plt.figure(figsize=(10,6))
plt.plot(error, color='purple', label='Prediction Error')
plt.title('Prediction Error (Real vs Predicted)')
plt.xlabel('Days')
plt.ylabel('Error')
plt.legend()
plt.show()

future_days = 10
last_data = scaled_data[-window_size:]  
future_predictions = []

for _ in range(future_days):
    pred = model.predict(last_data.reshape(1, window_size, 2))
    future_predictions.append(pred[0, 0])
    last_data = np.vstack((last_data[1:], np.array([[pred[0, 0], 0]])))  

future_predictions_rescaled = scaler.inverse_transform(
    np.hstack((np.array(future_predictions).reshape(-1, 1), np.zeros((future_days, 1)))))

plt.figure(figsize=(10,6))
plt.plot(np.arange(len(data)), data['Close'], color='blue', label='Giá cổ phiếu thực tế')
plt.plot(np.arange(len(data), len(data)+future_days), future_predictions_rescaled[:, 0], color='green', label='Giá cổ phiếu dự đoán')
plt.title('Stock Price Prediction (Real vs Predicted Future)')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.legend()
plt.show()
