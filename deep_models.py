import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------
# LOAD DATA
# ---------------------------
df = pd.read_csv("studentVle.csv")
df = df.sample(200000, random_state=42)
df = df.sort_values(["id_student","date"])

# ---------------------------
# FEATURES
# ---------------------------
df["time_gap"] = df.groupby("id_student")["date"].diff().fillna(0)
df["click_rate"] = df.groupby("id_student")["sum_click"].rolling(3).mean().reset_index(0,drop=True)
df["click_variance"] = df.groupby("id_student")["sum_click"].rolling(3).var().reset_index(0,drop=True)

df["low_attention"] = np.where(
    (df["time_gap"] > 5) | 
    (df["click_rate"] < 2) |
    (df["click_variance"] < 1),
    1,0
)

df = df.dropna()

# ---------------------------
# PREPARE SEQUENCES
# ---------------------------
features = ["sum_click","time_gap","click_rate","click_variance"]

scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

sequence_length = 5

X_seq = []
y_seq = []

for student in df["id_student"].unique():
    student_data = df[df["id_student"]==student]

    values = student_data[features].values
    labels = student_data["low_attention"].values

    for i in range(len(values)-sequence_length):
        X_seq.append(values[i:i+sequence_length])
        y_seq.append(labels[i+sequence_length])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# split
X_train,X_test,y_train,y_test = train_test_split(X_seq,y_seq,test_size=0.2,random_state=42)

train_loader = DataLoader(TensorDataset(torch.tensor(X_train).float(),
                                        torch.tensor(y_train).float()),
                                        batch_size=64, shuffle=True)

test_loader = DataLoader(TensorDataset(torch.tensor(X_test).float(),
                                       torch.tensor(y_test).float()),
                                       batch_size=64)


# =====================================================
# LSTM MODEL
# =====================================================
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(4,64,batch_first=True)
        self.fc = nn.Linear(64,1)

    def forward(self,x):
        out,_ = self.lstm(x)
        out = out[:,-1,:]
        return torch.sigmoid(self.fc(out))


# =====================================================
# TRANSFORMER MODEL
# =====================================================
class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=4,nhead=2)
        self.transformer = nn.TransformerEncoder(encoder_layer,num_layers=2)
        self.fc = nn.Linear(4,1)

    def forward(self,x):
        x = self.transformer(x)
        x = x[:,-1,:]
        return torch.sigmoid(self.fc(x))


# ---------------------------
# TRAIN FUNCTION
# ---------------------------
def train_model(model):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

    for epoch in range(5):
        total_loss=0
        for xb,yb in train_loader:
            preds = model(xb).squeeze()
            loss = criterion(preds,yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss+=loss.item()

        print(f"Epoch {epoch+1} Loss {total_loss:.4f}")

    return model


# ---------------------------
# EVALUATION FUNCTION
# ---------------------------
def evaluate(model):
    correct=0
    total=0

    with torch.no_grad():
        for xb,yb in test_loader:
            preds = model(xb).squeeze()
            preds = (preds>0.5).float()
            correct += (preds==yb).sum().item()
            total += len(yb)

    print("Accuracy:",correct/total)


# =====================================================
# RUN MODELS
# =====================================================

print("\nTraining LSTM...")
lstm = train_model(LSTMModel())
evaluate(lstm)

print("\nTraining Transformer...")
trans = train_model(TransformerModel())
evaluate(trans)
