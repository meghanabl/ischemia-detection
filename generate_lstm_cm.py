import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load Data
print("Loading data...")
df = pd.read_csv('ecg_dataset_72k_balanced.csv', header=None) 
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Convert labels
le = joblib.load('lstm_label_encoder.pkl')
y = le.transform(y)

X = X.reshape((X.shape[0], X.shape[1], 1))
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_test = X_test[:1500]
y_test = y_test[:1500]

X_test_t = torch.FloatTensor(X_test).to(device)
y_test_t = torch.LongTensor(y_test).to(device)

# 2. Define Advanced LSTM Model
class ECGLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, num_classes=3):
        super(ECGLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

num_classes = len(np.unique(y))
model = ECGLSTM(num_classes=num_classes).to(device)
model.load_state_dict(torch.load('lstm_model.pth', map_location=device, weights_only=True))
model.eval()

# 4. Evaluate and Metrics
print("Evaluating model...")
all_preds = []
test_data = TensorDataset(X_test_t, y_test_t)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

with torch.no_grad():
    total_batches = len(test_loader)
    for i, (inputs, _) in enumerate(test_loader):
        if i % 10 == 0:
            print(f"Processing batch {i}/{total_batches}...")
        test_outputs = model(inputs)
        _, predicted = torch.max(test_outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())

y_pred = np.array(all_preds)
y_true = y_test

from sklearn.metrics import classification_report

cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(cm)

# Save confusion matrix to CSV
cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in le.classes_], columns=[f"Pred_{c}" for c in le.classes_])
cm_df.to_csv("lstm_confusion_matrix.csv")
print("Saved confusion matrix table to lstm_confusion_matrix.csv")

# Generate and save classification report
report = classification_report(y_true, y_pred, target_names=[str(c) for c in le.classes_], output_dict=True, zero_division=0)
report_df = pd.DataFrame(report).transpose()
report_df.to_csv("lstm_classification_report.csv")
print("Saved classification report table to lstm_classification_report.csv")

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix - LSTM Severity Model')
plt.savefig('lstm_confusion_matrix.png')
print("Saved confusion matrix plot to lstm_confusion_matrix.png")
