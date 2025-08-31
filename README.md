# 🌱 Crop Prediction System  

This project is a **Machine Learning based Crop Prediction System** built using **Python, Flask, and Scikit-Learn**.  
It predicts the most suitable crop for cultivation based on soil and climate conditions.  

---

## 🚀 Features  
- Predicts the **best crop** for given soil nutrients & weather conditions.  
- User-friendly **Flask web interface**.  
- Machine learning model trained using **XGBoost / Random Forest**.  
- Interactive form for inputting:  
  - Nitrogen (N)  
  - Phosphorus (P)  
  - Potassium (K)  
  - Temperature  
  - Humidity  
  - pH  
  - Rainfall  
- Deployed locally with option to extend to **cloud platforms** (Heroku, AWS, etc.).  

---

## 📂 Project Structure  

CROP/
│── models/
│   ├── crop_model.pkl
│   ├── label_encoder.pkl
│   └── scaler.pkl
│── static/
│   └── style.css
│── templates/
│   └── index.html
│── app.py
│── app1.py
│── crop_nutrient_data.csv
│── README.md
