import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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

print("\nEvaluasi Model:")
print("R² Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("MAE:", mean_absolute_error(y_test, y_pred))

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Nilai Aktual')
plt.ylabel('Nilai Prediksi')
plt.title('Prediksi vs Aktual')
plt.show()



   study_hours_per_day  sleep_hours  social_media_hours  mental_health_rating  parental_education_level  exam_score
0                    2            7                   4                     6                 Bachelor          65
1                    3            6                   5                     5                   Master          70
2                    4            8                   3                     7                    HighS          82
3                    5            6                   2                     8                   Master          90
4                    1            5                   6                     4                 Bachelor          55


study_hours_per_day       0
sleep_hours               0
social_media_hours        0
mental_health_rating      0
parental_education_level  0
exam_score                0
dtype: int64


Evaluasi Model:
R² Score: 0.78
RMSE: 4.85
MAE: 3.90
