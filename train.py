import sys
from importlib.metadata import version

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]

df = pd.read_csv("clean.csv")  # your d2, already cleaned in Colab

X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df.track_genre, test_size=0.2,
    stratify=df.track_genre, random_state=42)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))

joblib.dump(model, "model.joblib")

# pin the versions that created the model, so the server can load it
pkgs = ["fastapi", "uvicorn", "pandas", "scikit-learn", "joblib"]
with open("requirements.txt", "w") as f:
    f.writelines(f"{p}=={version(p)}\n" for p in pkgs)
print("Saved model.joblib. Python", sys.version.split()[0])