import pandas as pd
import seaborn as sns
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# 1. LOAD DATA TITANIC
df = sns.load_dataset('titanic')

# 2. DATA CLEANING
df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
df['fare'] = df['fare'].fillna(df['fare'].median()) # Jaga-jaga kalau ada fare kosong

# 3. ENCODING
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['embarked'], drop_first=True)

# 4. TENTUKAN FITUR (X) & TARGET (y)
# Kita sederhanakan fiturnya biar gampang inputnya nanti
X = df[['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare']]
y = df['survived']

# 5. SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. SCALING (WAJIB BUAT K-NN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. LATIH K-NN
knn = KNeighborsClassifier(n_neighbors=5) # K=5 adalah standar
knn.fit(X_train_scaled, y_train)

# 8. CEK AKURASI (Syarat poin c)
y_pred = knn.predict(X_test_scaled)
print(f"Akurasi Model K-NN: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# 9. SIMPAN MODEL & SCALER
# Kita butuh dua-duanya buat di Flask nanti
pickle.dump(knn, open('model_knn.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))

print("✅ Model K-NN dan Scaler berhasil disimpan!")