# 1. IMPORT LIBRARY
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8,5)

print("Loading dataset...")
df = pd.read_csv("diabetes.csv")


# 2. DATA UNDERSTANDING
print("\n===== 5 DATA TERATAS =====")
print(df.head())

print("\n===== INFO DATASET =====")
print(df.info())

print("\n===== UKURAN DATASET =====")
print("Jumlah Baris:", df.shape[0])
print("Jumlah Kolom:", df.shape[1])


# 3. CEK MISSING VALUE AWAL
print("\n===== MISSING VALUE AWAL =====")
print(df.isnull().sum())


# 4. STATISTIK DESKRIPTIF AWAL
print("\n===== STATISTIK DESKRIPTIF AWAL =====")
print(df.describe())


# 5. DATA CLEANING (REPLACE NILAI 0 TIDAK LOGIS)
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols_with_zero] = df[cols_with_zero].replace(0, np.nan)

print("\n===== MISSING VALUE SETELAH REPLACE 0 =====")
print(df.isnull().sum())


# 6. IMPUTASI DENGAN MEDIAN
for col in cols_with_zero:
    df[col] = df[col].fillna(df[col].median())

print("\n===== MISSING VALUE SETELAH IMPUTASI =====")
print(df.isnull().sum())


# 7. STATISTIK DESKRIPTIF SETELAH CLEANING
print("\n===== STATISTIK DESKRIPTIF SETELAH CLEANING =====")
print(df.describe())


# 8. TABEL KARAKTERISTIK (MEAN ± SD)
summary_table = pd.DataFrame({
    "Variabel": df.columns,
    "Mean": df.mean().round(2),
    "Std Dev": df.std().round(2)
})

summary_table["Mean ± SD"] = summary_table["Mean"].astype(str) + " ± " + summary_table["Std Dev"].astype(str)

print("\n===== TABEL KARAKTERISTIK DATA =====")
print(summary_table[["Variabel", "Mean ± SD"]])


# 9. DISTRIBUSI OUTCOME
print("\n===== DISTRIBUSI OUTCOME =====")
print(df["Outcome"].value_counts())

print("\n===== PERSENTASE OUTCOME =====")
print(df["Outcome"].value_counts(normalize=True)*100)

plt.figure()
sns.countplot(x="Outcome", data=df)
plt.title("Distribusi Outcome (0 = Non Diabetes, 1 = Diabetes)")
plt.show()


# 10. HISTOGRAM
df.hist(figsize=(12,10), bins=20)
plt.suptitle("Histogram Distribusi Seluruh Variabel")
plt.tight_layout()
plt.show()


# 11. BOXPLOT
plt.figure(figsize=(12,6))
sns.boxplot(data=df)
plt.xticks(rotation=45)
plt.title("Boxplot Seluruh Variabel")
plt.show()


# 12. HEATMAP KORELASI
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Heatmap Korelasi Antar Variabel")
plt.show()


# 13. KORELASI TERHADAP OUTCOME
correlation_target = df.corr()["Outcome"].sort_values(ascending=False)

print("\n===== KORELASI TERHADAP OUTCOME =====")
print(correlation_target)

plt.figure()
correlation_target.drop("Outcome").plot(kind="bar")
plt.title("Korelasi Variabel terhadap Outcome")
plt.ylabel("Nilai Korelasi")
plt.show()


# 14. VISUALISASI FITUR UTAMA
important_features = ["Glucose", "BMI", "Age"]

for feature in important_features:
    plt.figure()
    sns.boxplot(x="Outcome", y=feature, data=df)
    plt.title(f"{feature} vs Outcome")
    plt.show()


# ================= TAMBAHAN LEVEL LANJUT =================

# 15. PAIRPLOT
sns.pairplot(df, hue="Outcome")
plt.show()


# 16. DISTRIBUSI GLUCOSE BERDASARKAN OUTCOME
plt.figure()
sns.histplot(data=df, x="Glucose", hue="Outcome", kde=True)
plt.title("Distribusi Glucose Berdasarkan Outcome")
plt.show()


# 17. SELESAI
print("\n===== EKSPLORASI DATA SELESAI =====")