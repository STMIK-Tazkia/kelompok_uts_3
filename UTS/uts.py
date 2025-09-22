import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

file_path = 'student_habits_performance.csv'
df = pd.read_csv(file_path)

print("Data Awal:\n", df.head())
print("\nJumlah Missing Values:\n", df.isnull().sum())

df = df.drop_duplicates()
df = df.drop(columns=['parental_education_level'])

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Korelasi Antar Variabel")
plt.show()

sns.pairplot(df, 
             x_vars=['study_hours_per_day', 'sleep_hours', 'social_media_hours', 'mental_health_rating'], 
             y_vars='exam_score', height=4, aspect=0.8, kind='reg')
plt.show()

selected_features = ['study_hours_per_day', 'sleep_hours', 'social_media_hours', 'mental_health_rating']
X = df[selected_features]
y = df['exam_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nEvaluasi Model Linear Regression:")
print("R² Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("MAE:", mean_absolute_error(y_test, y_pred))

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Nilai Aktual')
plt.ylabel('Nilai Prediksi')
plt.title('Prediksi vs Aktual (Linear Regression)')
plt.show()

df['Kategori_Skor'] = df['exam_score'].apply(lambda x: 'Tinggi' if x >= 70 else 'Rendah')

X_class = df[selected_features]
y_class = df['Kategori_Skor']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

nb_model = GaussianNB()
nb_model.fit(X_train_c, y_train_c)

y_pred_c = nb_model.predict(X_test_c)

print("\nEvaluasi Model Naive Bayes:")
print("Akurasi:", accuracy_score(y_test_c, y_pred_c))
print("\nConfusion Matrix:\n", confusion_matrix(y_test_c, y_pred_c))
print("\nClassification Report:\n", classification_report(y_test_c, y_pred_c))

plt.figure(figsize=(8,5))
plt.scatter(range(len(y_test_c)), y_test_c, label="Aktual", marker='o')
plt.scatter(range(len(y_pred_c)), y_pred_c, label="Prediksi", marker='x')
plt.title("Hasil Klasifikasi Naive Bayes")
plt.xlabel("Index Data")
plt.ylabel("Kategori Nilai")
plt.legend()
plt.show()
