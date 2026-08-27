import pickle
from flask import Flask, request, render_template, jsonify
from waitress import serve
import pandas as pd
import numpy as np  # Import for å bruke NaN

# Create the Flask app instance
app = Flask(__name__)

# Load the model
pipeline = pickle.load(open('model.pkl', 'rb'))

print("Expected number of features:", pipeline.n_features_in_)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Hent data fra JSON-body
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Ingen data mottatt eller feil format'}), 400
        
        # Konverter dataene til en liste med numeriske verdier i riktig rekkefølge
        input_data = pd.DataFrame([[
            int(data['alder']),
            int(data['utdanning']),
            int(data['blodtrykk']),
            int(data['hvite_blodlegemer']),
            int(data['respirasjonsfrekvens']),
            float(data['kroppstemperatur']),
            float(data['serumalbumin']),
            float(data['kreatinin']),
            int(data['natrium']),
            float(data['blod_ph']),
            float(data['blodurea_nitrogen']),
            float(data['urinmengde']),
            int(data['antall_komorbiditeter']),
            int(data['koma_score']),
            int(data['demens']),
            int(data['sykdomskategori_ARF/MOSF']),
            int(data['sykdomskategori_Cancer']),
            int(data['sykdom_underkategori_Coma']),
            int(data['kreft_metastatic']),
            int(data['lungefunksjon_interval_over_200']),
            float(data['ensemble_score']),
            np.nan,  # Setter death_ensemble til NaN
            float(data['sepsis_ph']),
            float(data['ensemble_overlevelsesestimat']),
            int(data['kjønn_male']),
            int(data['kreft_yes']),
            int(data['kreft_no']),
            int(data['diabetes_1']),
            int(data['sykdom_underkategori_MOSF w/Malig']),
            int(data['sykdom_underkategori_Lung Cancer']),
            int(data['sykdom_underkategori_Colon Cancer']),
            int(data['sykdom_underkategori_Cirrhosis']),
            int(data['sykdom_underkategori_COPD']),
            int(data['sykdom_underkategori_CHF']),
            int(data['sykdom_underkategori_ARF/MOSF w/Sepsis']),
            int(data['lungefunksjon_interval_under_100']),
            int(data['sykdomskategori_COPD/CHF/Cirrhosis']),
            int(data['lungefunksjon_interval_100-200']),
            float(data['hjertefrekvens'])
        ]])

        # Kjør prediksjonen
        prediction = pipeline.predict(input_data)[0]
        
        return jsonify({'prediction': prediction})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    serve(app, host='localhost', port=8080)

