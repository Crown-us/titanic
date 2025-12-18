from flask import Flask, render_template, request
import pickle
import pandas as pd
import seaborn as sns
import numpy as np

app = Flask(__name__)

# 1. Load Model & Assets
model = pickle.load(open('model_knn.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Load Data Statistik (Untuk Grafik)
df = sns.load_dataset('titanic')
stats = {
    'total': len(df),
    'selamat': len(df[df['survived'] == 1]),
    'korban': len(df[df['survived'] == 0]),
    'pria': len(df[df['sex'] == 'male']),
    'wanita': len(df[df['sex'] == 'female'])
}

riwayat_prediksi = []

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', history=riwayat_prediksi, stats=stats)

@app.route('/predict', methods=['POST'])
def predict():
    # Ambil Input
    pclass = int(request.form['pclass'])
    sex = int(request.form['sex'])
    age = float(request.form['age'])
    sibsp = int(request.form['sibsp'])
    parch = int(request.form['parch'])
    fare = float(request.form['fare'])

    # Preprocessing
    data_input = [[pclass, sex, age, sibsp, parch, fare]]
    data_scaled = scaler.transform(data_input)
    
    # --- BAGIAN PENTING: PREDIKSI & PROBABILITAS ---
    prediksi = model.predict(data_scaled)      # Hasil (0 atau 1)
    probs = model.predict_proba(data_scaled)   # Probabilitas [prob_0, prob_1]
    
    # Ambil nilai probabilitas tertinggi (Keyakinan Model)
    confidence = np.max(probs) * 100 

    if prediksi[0] == 1:
        hasil_label = "SELAMAT"
        warna = "success"
        pesan = "Mayoritas 'tetangga' data ini adalah penumpang yang selamat."
    else:
        hasil_label = "TIDAK SELAMAT"
        warna = "danger"
        pesan = "Mayoritas 'tetangga' data ini adalah korban jiwa."

    # Data untuk History
    data_baru = {
        'pclass': pclass,
        'sex': 'Wanita' if sex == 1 else 'Pria',
        'age': int(age),
        'hasil': hasil_label,
        'warna': warna,
        'conf': round(confidence, 1) # Kita simpan juga % nya
    }
    riwayat_prediksi.insert(0, data_baru)

    return render_template('index.html', 
                           result_text=hasil_label, 
                           result_color=warna, 
                           result_msg=pesan,
                           confidence=round(confidence, 2), # Kirim % ke HTML
                           history=riwayat_prediksi,
                           stats=stats)

if __name__ == '__main__':
    app.run(debug=True)