import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.svm import SVR
import joblib

# โหลด dataset
df = pd.read_csv("dataset/student_study_dataset.csv")

# ลบข้อมูลซ้ำ
df = df.drop_duplicates()

# เติม missing value
df = df.fillna(df.mean(numeric_only=True))

# แปลง categorical
df["previous_grade"] = df["previous_grade"].astype("category").cat.codes

# แยก feature กับ target
X = df.drop(["student_id","final_score"], axis=1)
y = df["final_score"]

# แบ่ง train test
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# โมเดล
rf = RandomForestRegressor()
gb = GradientBoostingRegressor()
svm = SVR()

model = VotingRegressor([
("rf",rf),
("gb",gb),
("svm",svm)
])

model.fit(X_train,y_train)

# save model
joblib.dump(model,"models/ml_model.pkl")

print("ML model trained and saved")