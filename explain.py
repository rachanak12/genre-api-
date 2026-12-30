import joblib
import pandas as pd

model = joblib.load("model.joblib")

# Extract the scaler and logistic regression
scaler = model.named_steps["standardscaler"]
lr = model.named_steps["logisticregression"]

features = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness",
    "valence", "tempo"
]

# The two jazz examples
data = pd.DataFrame([
    [0.290, 0.164, -15.755, 0.0302, 0.909, 3.52e-06, 0.0961, 0.231, 107.841],
    [0.717, 0.283, -8.335, 0.0778, 0.798, 0.0, 0.293, 0.935, 120.794]
], columns=features)

# Scale both examples
scaled = scaler.transform(data)

# Find jazz and classical class indices
jazz_idx = list(lr.classes_).index("jazz")
classical_idx = list(lr.classes_).index("classical")

# Calculate each feature's contribution to jazz vs classical
contributions = (
    (scaled[1] - scaled[0]) *
    (lr.coef_[jazz_idx] - lr.coef_[classical_idx])
)

result = pd.DataFrame({
    "Feature": features,
    "Contribution": contributions
})

print(result.reindex(
    result["Contribution"].abs().sort_values(
        ascending=False
    ).index
).to_string(index=False))