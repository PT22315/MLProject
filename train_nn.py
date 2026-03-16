import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

df = pd.read_csv("dataset/student_study_dataset.csv")

df = df.drop_duplicates()
df = df.fillna(df.mean(numeric_only=True))

df["previous_grade"] = df["previous_grade"].astype("category").cat.codes

X = df.drop(["student_id","final_score"], axis=1)
y = df["final_score"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

model = keras.Sequential([
layers.Dense(64,activation="relu",input_shape=(X_train.shape[1],)),
layers.Dense(32,activation="relu"),
layers.Dense(1)
])

model.compile(
optimizer="adam",
loss="mse",
metrics=["mae"]
)

model.fit(X_train,y_train,epochs=20)

model.save("models/nn_model.h5")

print("Neural Network trained")