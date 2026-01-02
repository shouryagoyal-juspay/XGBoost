import numpy as np
import pandas as pd
from backup_xgboost import XGBoostLike

#df = pd.read_csv("fraud_detection_dataset.csv")
df = pd.read_csv("data.csv")
df = df.select_dtypes(include=[np.number])
df = df.drop(columns=["isFlaggedFraud"])

y = df["isFraud"].values
X = df.drop(columns=["isFraud"]).values

X = X[:5000]
y = y[:5000]

model = XGBoostLike(
    n_estimators=20,
    learning_rate=0.1,
    max_depth=3, lambda_=1.0, gamma=15.0, min_child_weight=5.0
)

model.fit(X, y)
X2 = df.drop(columns=["isFraud"]).values
X2 = X2[5000:10000]
y2 = df["isFraud"].values
y2 = y2[5000:10000]
probs = model.predict_proba(X2)

for t in [0.5, 0.45, 0.4, 0.3, 0.2]:
    preds = (probs > t).astype(int)
    tp = ((preds == 1) & (y2 == 1)).sum()
    fp = ((preds == 1) & (y2 == 0)).sum()
    precision = tp / (tp + fp + 1e-9)
    fn = ((preds == 0) & (y2 == 1)).sum()
    recall = tp / (tp + fn + 1e-9)
    print(f"threshold={t:.2f}, recall={recall:.3f}, precision={precision:.3f}")
