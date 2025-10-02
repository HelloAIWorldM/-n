import urllib.request
from pyspark.sql import SparkSession
from pyspark.sql.functions import lit
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import pandas as pd
import numpy as np

# ================== 1. Tạo Spark session ==================
spark = SparkSession.builder.appName("DuDoanChatLuongRuou").getOrCreate()

# ================== 2. Đọc dữ liệu ==================
df_red = spark.read.csv("winequality-red.csv", header=True, inferSchema=True, sep=";")
df_red = df_red.withColumn("type", lit(1))  # 1 = Rượu vang đỏ

df_white = spark.read.csv("winequality-white.csv", header=True, inferSchema=True, sep=";")
df_white = df_white.withColumn("type", lit(0))  # 0 = Rượu vang trắng

# Kết hợp 2 tập
df = df_red.unionByName(df_white)

print("Cấu trúc DataFrame:")
df.printSchema()

# ================== 3. Xử lý đặc trưng ==================
feature_columns = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol", "type"
]

assembler = VectorAssembler(inputCols=feature_columns, outputCol="features")
df_assembled = assembler.transform(df)

# ================== 4. Chia tập train/test ==================
train, test = df_assembled.randomSplit([0.8, 0.2], seed=42)

# ================== 5. Huấn luyện mô hình ==================
rfc = RandomForestClassifier(labelCol="quality", featuresCol="features", numTrees=200, maxDepth=10)
model = rfc.fit(train)

# ================== 6. Dự đoán ==================
predictions = model.transform(test)

# ================== 7. Đánh giá bằng Spark ==================
evaluator_accuracy = MulticlassClassificationEvaluator(
    labelCol="quality", predictionCol="prediction", metricName="accuracy"
)
accuracy = evaluator_accuracy.evaluate(predictions)

evaluator_f1_macro = MulticlassClassificationEvaluator(
    labelCol="quality", predictionCol="prediction", metricName="f1"
)
f1_macro = evaluator_f1_macro.evaluate(predictions)

print(f"\nĐộ chính xác (Accuracy - Spark): {accuracy:.4f}")
print(f"Macro F1 Score (Spark): {f1_macro:.4f}")

# ================== 8. Chuyển sang Pandas để phân tích ==================
actual_pred_df = predictions.select("quality", "prediction", "type").toPandas()
actual = actual_pred_df["quality"].astype(int).values
predicted = actual_pred_df["prediction"].astype(int).values

# Weighted F1 bằng sklearn
f1_weighted = f1_score(actual, predicted, average="weighted")
print(f"Weighted F1 Score (sklearn): {f1_weighted:.4f}")

# Báo cáo chi tiết
print(classification_report(actual, predicted, zero_division=0))
f1_weighted = f1_score(actual, predicted, average="weighted", zero_division=0)

# ================== 9. Tầm quan trọng của đặc trưng ==================
importances = model.featureImportances.toArray()
feat_importance_df = pd.DataFrame({"Đặc trưng": feature_columns, "Độ quan trọng": importances})
feat_importance_df = feat_importance_df.sort_values("Độ quan trọng", ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(
    x="Độ quan trọng",
    y="Đặc trưng",
    data=feat_importance_df,
    hue="Đặc trưng",
    palette="viridis",
    dodge=False
)
plt.legend([],[], frameon=False)  # tắt legend
plt.title("Mức độ quan trọng của các đặc trưng (Random Forest)")
plt.tight_layout()
plt.show()

# ================== 10. Độ chính xác theo từng hạng chất lượng ==================
acc_per_class = {}
for label in np.unique(actual):
    mask = (actual == label)
    acc_per_class[label] = (predicted[mask] == actual[mask]).mean()

plt.figure(figsize=(8, 5))
plt.bar(acc_per_class.keys(), acc_per_class.values(), color="skyblue")
plt.xlabel("Hạng chất lượng rượu")
plt.ylabel("Độ chính xác")
plt.title("Độ chính xác theo từng hạng chất lượng")
plt.show()

# ================== 11. Ma trận nhầm lẫn ==================
cm = confusion_matrix(actual, predicted)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Dự đoán")
plt.ylabel("Thực tế")
plt.title("Ma trận nhầm lẫn")
plt.show()

# ================== 12. Biểu đồ stacked bar ==================
compare_df = pd.DataFrame({"Thực tế": actual, "Dự đoán": predicted, "Loại": actual_pred_df["type"]})

# --- 12.1 Chung cho cả rượu đỏ và trắng
crosstab_all = pd.crosstab(compare_df["Thực tế"], compare_df["Dự đoán"])
ax = crosstab_all.plot(kind="bar", stacked=True, figsize=(10, 6), colormap="Set2")
plt.title("Biểu đồ: Tất cả rượu (Thực tế vs Dự đoán)")
plt.xlabel("Chất lượng rượu (Thực tế)")
plt.ylabel("Số lượng mẫu")
plt.legend(title="Dự đoán")
plt.xticks(rotation=0)  
plt.tight_layout()
plt.show()

# --- 12.2 Riêng rượu đỏ
compare_red = compare_df[compare_df["Loại"] == 1]
crosstab_red = pd.crosstab(compare_red["Thực tế"], compare_red["Dự đoán"])
ax = crosstab_red.plot(kind="bar", stacked=True, figsize=(10, 6), colormap="Set1")
plt.title("Biểu đồ: Rượu đỏ (Thực tế vs Dự đoán)")
plt.xlabel("Chất lượng rượu đỏ (Thực tế)")
plt.ylabel("Số lượng mẫu")
plt.legend(title="Dự đoán")
plt.xticks(rotation=0) 
plt.tight_layout()
plt.show()

# --- 12.3 Riêng rượu trắng
compare_white = compare_df[compare_df["Loại"] == 0]
crosstab_white = pd.crosstab(compare_white["Thực tế"], compare_white["Dự đoán"])
ax = crosstab_white.plot(kind="bar", stacked=True, figsize=(10, 6), colormap="Set3")
plt.title("Biểu đồ stacked bar: Rượu trắng (Thực tế vs Dự đoán)")
plt.xlabel("Chất lượng rượu trắng (Thực tế)")
plt.ylabel("Số lượng mẫu")
plt.legend(title="Dự đoán")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# ================== 13. Dừng Spark ==================
spark.stop()
