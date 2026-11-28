# AI-Driven Academic Performance Predictor
### Final Year Project – Computer Science

---

## How to Run (follow these steps in order)

### Step 0 – Install dependencies (one time only)
```bash
pip install flask scikit-learn pandas numpy matplotlib seaborn joblib
```

### Step 1 – Generate the dataset
```bash
python generate_data.py
```

### Step 2 – Clean and preprocess the data
```bash
python preprocess.py
```

### Step 3 – Train the models and generate screenshots
```bash
python train_models.py
```

### Step 4 – Launch the web application
```bash
python app.py
```
Then open your browser at: **http://127.0.0.1:5000**

---

## Project Files

| File | Purpose |
|------|---------|
| `generate_data.py` | Simulates 5,000 Nigerian university student records |
| `preprocess.py` | Cleans, encodes and scales the dataset |
| `train_models.py` | Trains 5 ML models and generates 14 evaluation screenshots |
| `app.py` | Flask web application (4 pages + JSON API) |
| `requirements.txt` | Python package dependencies |
| `data/` | Raw and cleaned CSV datasets |
| `models/` | Saved model, encoders, scaler, metadata |
| `screenshots/` | All 14 evaluation chart screenshots |

## Web Application Pages

| Page | URL | Description |
|------|-----|-------------|
| Dashboard | `/` | Model metrics and feature importance overview |
| Predict Student | `/predict` | Enter student details to get Pass/Fail prediction |
| Batch Upload | `/batch` | Upload CSV to predict an entire cohort |
| Analytics | `/analytics` | Interactive charts and cross-validation results |
| JSON API | `/api/predict` | POST JSON to get prediction programmatically |

## Input Features (11 total)

| Feature | Range |
|---------|-------|
| Gender | Male / Female |
| Department | 29 departments |
| Level | 100 – 500 Level |
| Session | 2022/2023 – 2025/2026 |
| Attendance Rate | 0 – 100% |
| CA Score | 0 – 40 marks |
| Exam Score | 0 – 60 marks |
| CGPA | 0.00 – 5.00 |
| LMS Logins | Count per semester |
| Assignment Rate | 0.00 – 1.00 |
| Quiz Score | 0 – 20 marks |
