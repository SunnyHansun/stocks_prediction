import numpy as np
import torch
import torch.nn as nn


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


# Load data.npz (data_processing.py) and returns float32 torch tensors
def load_data(path="data.npz"):
    d = np.load(path)
    return {k: torch.tensor(d[k], dtype=torch.float32) for k in d.files}