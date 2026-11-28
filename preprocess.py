"""
preprocess.py
Step 2 - Cleans, encodes and scales the dataset.
Usage: python preprocess.py
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import joblib, os

BASE        = os.path.dirname(os.path.abspath(__file__))
DATA_RAW    = os.path.join(BASE, 'data', 'student_data.csv')
DATA_CLEAN  = os.path.join(BASE, 'data', 'student_data_clean.csv')
ENC_PATH    = os.path.join(BASE, 'models', 'encoders.pkl')
SCALER_PATH = os.path.join(BASE, 'models', 'scaler.pkl')
os.makedirs(os.path.join(BASE, 'models'), exist_ok=True)

CATEGORICAL  = ['Gender', 'Department', 'Session']
NUMERICAL    = ['Attendance_Rate', 'CA_Score', 'Exam_Score', 'CGPA',
                'LMS_Logins', 'Assignment_Rate', 'Quiz_Score']
FEATURE_COLS = NUMERICAL + ['Gender_enc', 'Department_enc', 'Level', 'Session_enc']
TARGET       = 'Result'


def run():
    print("=" * 55)
    print("  AI Academic Performance Predictor - Preprocessing")
    print("=" * 55)

    df = pd.read_csv(DATA_RAW)
    print(f"\n[STEP 1] Raw dataset loaded")
    print(f"         Shape   : {df.shape}")
    print(f"         Missing :\n{df.isnull().sum()[df.isnull().sum()>0].to_string()}")

    # Drop rows missing >40% of fields
    thresh = int(0.6 * df.shape[1])
    df = df.dropna(thresh=thresh)
    print(f"\n[STEP 2] Rows with >40% missing dropped -> Shape: {df.shape}")

    # Mean imputation for numerical columns
    print(f"\n[STEP 3] Mean imputation for missing numerical values")
    for col in NUMERICAL:
        if df[col].isnull().any():
            mean_val = df[col].mean()
            df[col] = df[col].fillna(round(mean_val, 2))
            print(f"         '{col}' imputed with mean = {mean_val:.2f}")

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"\n[STEP 4] Duplicates removed: {before - len(df)} rows dropped")

    # IQR outlier clipping
    print(f"\n[STEP 5] Outlier clipping (IQR method)")
    for col in NUMERICAL:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5*IQR, Q3 + 1.5*IQR
        outliers = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lo, hi)
        print(f"         '{col}': {outliers} outliers clipped to [{lo:.2f}, {hi:.2f}]")

    # Hard domain clamps
    df['Attendance_Rate'] = df['Attendance_Rate'].clip(0, 100)
    df['CA_Score']        = df['CA_Score'].clip(0, 40)
    df['Exam_Score']      = df['Exam_Score'].clip(0, 60)
    df['CGPA']            = df['CGPA'].clip(0, 5)
    df['Assignment_Rate'] = df['Assignment_Rate'].clip(0, 1)

    # Label encoding
    print(f"\n[STEP 6] Label encoding categorical features")
    encoders = {}
    for col in CATEGORICAL:
        le = LabelEncoder()
        df[f'{col}_enc'] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"         '{col}' encoded -> classes: {list(le.classes_)[:5]}{'...' if len(le.classes_)>5 else ''}")
    joblib.dump(encoders, ENC_PATH)
    print(f"         Encoders saved -> {ENC_PATH}")

    # Min-Max scaling
    print(f"\n[STEP 7] Min-Max scaling all features to [0, 1]")
    scaler = MinMaxScaler()
    X = pd.DataFrame(scaler.fit_transform(df[FEATURE_COLS]), columns=FEATURE_COLS)
    joblib.dump(scaler, SCALER_PATH)
    print(f"         Scaler saved -> {SCALER_PATH}")

    df.reset_index(drop=True).to_csv(DATA_CLEAN, index=False)
    print(f"\n[OK] Clean dataset saved -> {DATA_CLEAN}")
    print(f"     Final shape : {df.shape}")
    print(f"     Pass : {df[TARGET].sum():,} ({df[TARGET].mean()*100:.1f}%)")
    print(f"     Fail : {(df[TARGET]==0).sum():,} ({(df[TARGET]==0).mean()*100:.1f}%)")

    return X, df[TARGET]


if __name__ == '__main__':
    run()
