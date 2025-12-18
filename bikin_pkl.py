import pandas as pd
import seaborn as sns
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("⏳ Sedang memproses data Titanic...")

# 1. LOAD & BERSIHIN DATA
df = sns.load_dataset('titanic')
df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
df['fare'] = df['fare'].fillna(df['fare'].median())

# 2. UBAH HURUF JADI ANGKA
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['embarked'], drop_first=True)

# 3. PILIH FITUR
X = df[['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare']]
y = df['survived']

# 4. SCALING DATA (Wajib buat K-NN)
# Ini langkah penting biar file scaler.pkl terbentuk
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. TRAINING MODEL K-NN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_scaled, y)

# 6. CETAK (GENERATE) 2 FILE PKL
print("💾 Sedang menyimpan file .pkl...")

# Simpan Model Otaknya
pickle.dump(knn, open('model_knn.pkl', 'wb'))

# Simpan Scaler (Alat ukurnya)
pickle.dump(scaler, open('scaler.pkl', 'wb'))

print("✅ SUKSES! Cek folder lu sekarang.")
print("   1. model_knn.pkl (Sudah ada)")
print("   2. scaler.pkl    (Sudah ada)")