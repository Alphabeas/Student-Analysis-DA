import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("studentVle.csv")

# SAMPLE DATA FOR SPEED
df = df.sample(200000, random_state=42)

# SORT CHRONOLOGICALLY
df = df.sort_values(["id_student", "date"])


# -------------------------
# FEATURE ENGINEERING
# -------------------------
df["time_gap"] = df.groupby("id_student")["date"].diff().fillna(0)

df["click_rate"] = df.groupby("id_student")["sum_click"]\
                     .rolling(3).mean().reset_index(0,drop=True)

df["click_variance"] = df.groupby("id_student")["sum_click"]\
                         .rolling(3).var().reset_index(0,drop=True)


# -------------------------
# LABEL CREATION
# -------------------------
df["low_attention"] = np.where(
    (df["time_gap"] > 5) |
    (df["click_rate"] < 2) |
    (df["click_variance"] < 1),
    1, 0
)

df = df.dropna()


# -------------------------
# FEATURES + TARGET
# -------------------------
X = df[["sum_click","time_gap","click_rate","click_variance"]]
y = df["low_attention"]

# SCALE
scaler = StandardScaler()
X = scaler.fit_transform(X)

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)


# -------------------------
# CONFUSION MATRIX FUNCTION
# -------------------------
def show_cm(y_test,preds,title):
    cm = confusion_matrix(y_test,preds)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    plt.title(title)
    plt.savefig(f"{title}_CM.png")
    plt.close()


# -------------------------
# ROC CURVE FUNCTION
# -------------------------
def plot_roc(y_test, probs, title):
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title + " ROC Curve")
    plt.legend()
    plt.savefig(f"{title}_ROC.png")
    plt.close()


# -------------------------
# MODELS
# -------------------------
models = {
    "LogisticRegression": LogisticRegression(),
    "XGBoost": XGBClassifier(),
    "LightGBM": LGBMClassifier()
}


# -------------------------
# TRAIN + EVALUATE
# -------------------------
for name, model in models.items():
    print("\n", "="*60)
    print(name)
    print("="*60)

    # TRAIN
    model.fit(X_train, y_train)

    # PREDICTIONS
    preds = model.predict(X_test)

    # PROBABILITIES (for ROC)
    if hasattr(model,"predict_proba"):
        probs = model.predict_proba(X_test)[:,1]
    else:
        probs = preds

    # METRICS
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    # PLOTS
    show_cm(y_test,preds,name)
    plot_roc(y_test,probs,name)


print("\nAll models trained successfully.")
print("Confusion matrices + ROC curves saved as images.")
