import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

model = joblib.load("model.joblib")
app = FastAPI(title="Genre Classifier")


class Track(BaseModel):
    danceability: float = Field(ge=0, le=1)
    energy: float = Field(ge=0, le=1)
    loudness: float = Field(ge=-60, le=5)
    speechiness: float = Field(ge=0, le=1)
    acousticness: float = Field(ge=0, le=1)
    instrumentalness: float = Field(ge=0, le=1)
    liveness: float = Field(ge=0, le=1)
    valence: float = Field(ge=0, le=1)
    tempo: float = Field(ge=0, le=260)


songs = pd.read_csv("songs.csv").fillna("")


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/search")
def search(q: str):
    hit = songs.track_name.str.contains(q, case=False, regex=False)
    return songs[hit].head(10).to_dict(orient="records")


@app.post("/predict")
def predict(track: Track):
    row = pd.DataFrame([track.model_dump()])
    probs = dict(zip(model.classes_, model.predict_proba(row)[0].round(3).tolist()))
    return {"genre": max(probs, key=probs.get), "probabilities": probs}
