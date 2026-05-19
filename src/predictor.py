
import joblib


class StockPredictor:
    def __init__(self, model_path):
        # Memuat model saat class dipanggil
        self.model = joblib.load(model_path)

    def predict(self, data_input):
        # Lakukan prediksi
        hasil = self.model.predict(data_input)
        return hasil
