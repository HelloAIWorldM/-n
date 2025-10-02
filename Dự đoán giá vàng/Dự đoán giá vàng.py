import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import matplotlib.pyplot as plt

# ============================
# 1. Đọc và tiền xử lý dữ liệu
# ============================
df = pd.read_csv(r"C:\Users\ttan5\OneDrive\Desktop\Gold Price (2013-2023).csv")

# Chuyển Date sang datetime
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
df = df.sort_values('Date')
df.set_index('Date', inplace=True)

# Chuyển đổi cột số
for col in ['Price', 'Open', 'High', 'Low']:
    df[col] = df[col].str.replace(',', '').astype(float)

# Xử lý Volume (K -> nghìn, M -> triệu)
def parse_volume(x):
    if pd.isna(x) or x == '':
        return 0
    x = str(x)
    if 'K' in x:
        return float(x.replace('K','')) * 1_000
    elif 'M' in x:
        return float(x.replace('M','')) * 1_000_000
    else:
        return float(x)
df['Vol.'] = df['Vol.'].apply(parse_volume)

# Loại bỏ Change % vì rò rỉ dữ liệu
df.drop(columns=['Change %'], inplace=True)

# ============================
# 2. Tạo đặc trưng
# ============================

# Lag features (ngày trước đó)
for lag in range(1, 6):
    df[f'Price_lag{lag}'] = df['Price'].shift(lag)
    df[f'Open_lag{lag}']  = df['Open'].shift(lag)
    df[f'High_lag{lag}']  = df['High'].shift(lag)
    df[f'Low_lag{lag}']   = df['Low'].shift(lag)
    df[f'Vol_lag{lag}']   = df['Vol.'].shift(lag)

# Rolling statistics
df['MA5'] = df['Price'].rolling(window=5).mean()
df['MA10'] = df['Price'].rolling(window=10).mean()
df['STD5'] = df['Price'].rolling(window=5).std()

# Mục tiêu: Giá ngày mai
df['Target'] = df['Price'].shift(-1)

df.dropna(inplace=True)

# Chọn đặc trưng và mục tiêu
features = [col for col in df.columns if col not in ['Price', 'Target']]
X = df[features]
y = df['Target']

# Chia train/test (80% train, 20% test, giữ thứ tự thời gian)
train_size = int(len(X) * 0.8)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# ============================
# 3. Huấn luyện mô hình
# ============================

# --- XGBoost ---
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)

# --- Random Forest ---
rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    random_state=42
)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# ============================
# 4. Đánh giá mô hình
# ============================
def evaluate_model(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"--- {name} ---")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    print()

evaluate_model("XGBoost", y_test, y_pred_xgb)
evaluate_model("Random Forest", y_test, y_pred_rf)

# ============================
# 5. Trực quan
# ============================

# So sánh dự đoán của cả 2 mô hình
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test, label='Giá thực tế', color='blue')
plt.plot(y_test.index, y_pred_xgb, label='XGBoost dự đoán', color='red')
plt.plot(y_test.index, y_pred_rf, label='Random Forest dự đoán', color='green')
plt.title('Dự đoán giá vàng ngày mai: XGBoost vs Random Forest')
plt.xlabel('Ngày')
plt.ylabel('Giá Vàng (USD)')
plt.legend()
plt.grid(True)
plt.show()

# Biểu đồ XGBoost
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test, label='Giá thực tế', color='blue')
plt.plot(y_test.index, y_pred_xgb, label='Giá dự đoán (XGBoost)', color='red')
plt.title('Giá vàng thực tế vs dự đoán (XGBoost)')
plt.xlabel('Ngày')
plt.ylabel('Giá Vàng (USD)')
plt.legend()
plt.grid(True)
plt.show()

# Biểu đồ Random Forest
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test, label='Giá thực tế', color='blue')
plt.plot(y_test.index, y_pred_rf, label='Giá dự đoán (Random Forest)', color='green')
plt.title('Giá vàng thực tế vs dự đoán (Random Forest)')
plt.xlabel('Ngày')
plt.ylabel('Giá Vàng (USD)')
plt.legend()
plt.grid(True)
plt.show()

# ============================
# 6. Biểu đồ độ chính xác: Histogram sai số
# ============================

# Tính sai số
error_xgb = y_test - y_pred_xgb
error_rf = y_test - y_pred_rf

# Histogram sai số cho XGBoost
plt.figure(figsize=(10, 6))
plt.hist(error_xgb, bins=30, color='red', alpha=0.7, edgecolor='black')
plt.title('Phân phối sai số dự đoán giá vàng (XGBoost)')
plt.xlabel('Sai số (USD)')
plt.ylabel('Tần suất')
plt.grid(True)
plt.show()

# Histogram sai số cho Random Forest
plt.figure(figsize=(10, 6))
plt.hist(error_rf, bins=30, color='green', alpha=0.7, edgecolor='black')
plt.title('Phân phối sai số dự đoán giá vàng (Random Forest)')
plt.xlabel('Sai số (USD)')
plt.ylabel('Tần suất')
plt.grid(True)
plt.show()
