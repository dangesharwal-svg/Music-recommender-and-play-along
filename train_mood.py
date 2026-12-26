"""Run once: python train_mood.py  (needs DEAM audio and annotation CSV)"""
import os
import joblib
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from features import extract

AUDIO = "MEMD_audio"
CSV = "static_annotations_averaged_songs_1_2000.csv"

table = pd.read_csv(CSV)
table.columns = table.columns.str.strip()

X, valence, arousal = [], [], []
for row in table.itertuples():
    path = os.path.join(AUDIO, f"{int(row.song_id)}.mp3")
    if not os.path.exists(path):
        continue
    X.append(extract(path)[0])
    valence.append(row.valence_mean)
    arousal.append(row.arousal_mean)

if not X:
    raise SystemExit("No songs found. Check the MEMD_audio folder.")

models = {}
for name, target in [("valence", valence), ("arousal", arousal)]:
    a, b, c, d = train_test_split(X, target, test_size=0.2, random_state=42)
    model = make_pipeline(StandardScaler(), SVR(C=1))
    model.fit(a, c)
    print(name, "R2 score:", round(r2_score(d, model.predict(b)), 2))
    models[name] = model
joblib.dump(models, "mood.pkl")
