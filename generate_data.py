"""
generate_data.py
Step 1 - Run this first to create the student dataset.
Usage: python generate_data.py
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 5000

DEPARTMENTS = [
    'Computer Science', 'Software Engineering', 'Information Technology',
    'Cyber Security', 'Data Science',
    'Electrical Engineering', 'Mechanical Engineering', 'Civil Engineering',
    'Chemical Engineering', 'Systems Engineering',
    'Medicine and Surgery', 'Pharmacy', 'Nursing Science', 'Medical Laboratory Science',
    'Law', 'Accounting', 'Business Administration', 'Banking and Finance',
    'Economics', 'Mass Communication', 'Public Administration',
    'Education', 'Agriculture', 'Biochemistry', 'Microbiology',
    'Mathematics', 'Physics', 'Chemistry', 'Statistics',
]
GENDERS  = ['Male', 'Female']
LEVELS   = [100, 200, 300, 400, 500]
SESSIONS = ['2022/2023', '2023/2024', '2024/2025', '2025/2026']

attendance      = np.clip(np.random.normal(72, 15, N), 0, 100)
ca_score        = np.clip(np.random.normal(26,  7, N), 0, 40)
exam_score      = np.clip(np.random.normal(38, 12, N), 0, 60)
cgpa            = np.clip(np.random.normal(3.12, 0.78, N), 0, 5)
lms_logins      = np.clip(np.random.normal(45, 20, N), 0, 150).astype(int)
assignment_rate = np.clip(np.random.normal(0.70, 0.20, N), 0, 1)
quiz_score      = np.clip(np.random.normal(14, 4, N), 0, 20)
gender          = np.random.choice(GENDERS, N)
department      = np.random.choice(DEPARTMENTS, N)
level           = np.random.choice(LEVELS, N)
session         = np.random.choice(SESSIONS, N)

score     = (0.30*(ca_score/40) + 0.30*(exam_score/60) +
             0.20*(attendance/100) + 0.10*(cgpa/5) + 0.10*assignment_rate)
noise     = np.random.normal(0, 0.05, N)
prob_pass = 1 / (1 + np.exp(-10*(score + noise - 0.56)))
outcome   = (prob_pass > 0.50).astype(int)

df = pd.DataFrame({
    'StudentID'      : [f'STU{str(i+1).zfill(5)}' for i in range(N)],
    'Gender'         : gender,
    'Department'     : department,
    'Level'          : level,
    'Session'        : session,
    'Attendance_Rate': np.round(attendance, 2),
    'CA_Score'       : np.round(ca_score, 2),
    'Exam_Score'     : np.round(exam_score, 2),
    'CGPA'           : np.round(cgpa, 2),
    'LMS_Logins'     : lms_logins,
    'Assignment_Rate': np.round(assignment_rate, 2),
    'Quiz_Score'     : np.round(quiz_score, 2),
    'Result'         : outcome
})

for col in ['Attendance_Rate', 'CA_Score', 'LMS_Logins', 'Quiz_Score']:
    mask = np.random.choice([True, False], N, p=[0.03, 0.97])
    df.loc[mask, col] = np.nan

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'student_data.csv')
os.makedirs(os.path.dirname(out), exist_ok=True)
df.to_csv(out, index=False)

print(f"[OK] Dataset saved -> {out}")
print(f"     Shape : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"     Pass  : {outcome.sum():,} ({outcome.mean()*100:.1f}%)")
print(f"     Fail  : {(1-outcome).sum():,} ({(1-outcome).mean()*100:.1f}%)")
print(df.head(5).to_string())
