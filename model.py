import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# the GRU model for next-day S&P 500 prediction
class GRUModel(nn.Module):
    """
    GRU model for next-day S&P 500 prediction.

    Input:  (batch, seq_len, 3)
    Output: (batch, 1)
    """

    def __init__(self, input_size=3, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # input shape (batch, seq_len, features)
            dropout=dropout if num_layers > 1 else 0.0,  # dropout between GRU layers
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    # forward pass, we only need the last hidden state of the last GRU layer
    def forward(self, x):
        # x: (batch, seq_len, input_size)
        # out: hidden states of the last GRU layer at every time step
        # h_n: final hidden state of every layer, shape (num_layers, batch, hidden)
        out, h_n = self.gru(x)

        last_hidden = h_n[-1]     
        last_hidden = self.dropout(last_hidden)
        return self.fc(last_hidden)        # (batch, 1)
        
    def backward_pass(self, pred, target, optim) -> float:
        # pred is the scalar prediction on a data point
        # target is the true closing value
        # optim is the optimizer that will update weights
        mse = nn.MSELoss()
        loss = mse(pred, target)
        # reset the gradients
        optim.zero_grad()
        loss.backward()
        optim.step()
        return loss.item()

def train(model, inputs, targets, optim) -> list:
  # model is the GRU model that needs to be trained
  # inputs refers to the training data
  # optim is the optimizer that will update weights
  losses = []
  for i in range(inputs.size(0)):
    pred = model.forward(inputs[i])
    loss = model.backward_pass(pred, targets[i], optim)
    losses.append(loss)
  return losses

def valid(model, inputs, targets) -> list:
  losses = []
  for i in range(inputs.size(0)):
    pred = model.forward(inputs[i])
    mse = nn.MSELoss()
    loss = mse(pred, targets[i])
    losses.append(loss.item())
  return losses


# Load data.npz (data_processing.py) and returns float32 torch tensors
def load_data(path="data.npz"):
    d = np.load(path)
    return {k: torch.tensor(d[k], dtype=torch.float32) for k in d.files}

data = load_data()
model = GRUModel()
optim = torch.optim.Adam(list(model.parameters()), lr = 0.01)
training_losses = train(model, data["X_train"], data["y_train"], optim)
plt.plot(training_losses, label="Training MSE")
valid_losses = valid(model, data["X_val"], data["y_val"])
plt.plot(valid_losses, label="Validation MSE")
