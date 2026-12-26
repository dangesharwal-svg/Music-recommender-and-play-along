"""Run once: python train_genre.py  (needs the GTZAN folder genres_original/)"""
import glob
import os
import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from features import extract

X, y = [], []
for path in sorted(glob.glob("genres_original/*/*.wav")):
    try:
        X.append(extract(path)[0])
        y.append(os.path.basename(os.path.dirname(path)))
    except Exception:
        print("Skipped", path)

if not X:
    raise SystemExit("No songs found. Check the genres_original folder.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
model = make_pipeline(StandardScaler(), SVC(C=10))
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
joblib.dump(model, "genre.pkl")
