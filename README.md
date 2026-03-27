# 🏠 California Housing Price Prediction (ML Pipeline)

An end-to-end machine learning project that predicts housing prices in California using structured data. This project demonstrates data preprocessing, feature engineering, pipeline construction, model training, and inference using Scikit-learn.

---

## 🚀 Overview

This project builds a complete ML pipeline to predict `median_house_value` based on features like income, location, population, and housing characteristics.

It follows a production-style workflow:

* Data preprocessing using pipelines
* Stratified sampling for better data distribution
* Model training and evaluation
* Saving model and pipeline for reuse
* Running inference on new data

---

## 📊 Dataset

* Source: California Housing Dataset
* Features include:

  * Median income
  * Housing median age
  * Total rooms & bedrooms
  * Population & households
  * Ocean proximity (categorical)

---

## ⚙️ Features Implemented

* ✅ Stratified Train-Test Split (based on income category)
* ✅ Handling missing values (Median Imputation)
* ✅ Feature scaling (StandardScaler)
* ✅ Categorical encoding (OneHotEncoder)
* ✅ ColumnTransformer-based preprocessing pipeline
* ✅ Model training using Random Forest Regressor
* ✅ Model evaluation using RMSE & Cross Validation
* ✅ Model & pipeline serialization using Joblib
* ✅ Inference on unseen data

---

## 🧱 Project Structure

```bash
housing-ml/
│
├── data/
│   ├── housing.csv
│   ├── input.csv
│   └── output.csv
│
├── models/
│   ├── model.pkl
│   └── pipeline.pkl
│
├── src/
│   ├── train.py
│   ├── predict.py
│   └── pipeline.py
│
├── requirements.txt
└── README.md
```

---

## 🔄 ML Pipeline Flow

```
Raw Data → Preprocessing Pipeline → Model Training → Saved Model → Inference
```

---

## ▶️ How to Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 2️⃣ Train the Model

```bash
python src/train.py
```

This will:

* Train the model
* Save `model.pkl` and `pipeline.pkl`

---

### 3️⃣ Run Inference

```bash
python src/predict.py
```

This will:

* Load saved model & pipeline
* Predict housing prices for `input.csv`
* Save results to `output.csv`

---

## 📈 Model Used

* Random Forest Regressor
* Evaluated using Root Mean Squared Error (RMSE)
* Cross-validation applied for performance estimation

---

## 🛠️ Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib

---

## ⚠️ Limitations

* No hyperparameter tuning
* Basic feature engineering
* No deployment (API/UI)
* Model performance can be improved

---

## 🚀 Future Improvements

* Add Hyperparameter Tuning (GridSearchCV / RandomizedSearchCV)
* Build API using FastAPI / Flask
* Add Streamlit dashboard for visualization
* Deploy model on cloud (AWS / Render / HuggingFace)

---

## 👨‍💻 Author

Built as part of hands-on learning in Machine Learning and real-world pipeline implementation.

---

## ⭐ If you found this useful

Give it a star ⭐ and feel free to fork or contribute!
