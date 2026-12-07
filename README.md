# stocks_prediction

# Data Processing Notes
The data is normalized using sklearn StandardScaler and organized into 20-day sliding window training samples. These can all be converted to tensors if we want to use pyTorch. Here's the resulting files:

Data.npz: load using numpy, contains 3D array

    Features: 
    [curr open / previous close, 
    curr close / previous close, 
    (high-low) / previous close]

    Target:
    next day's close / curr day's close

    Shape:
    X_train, y_train: (15173, 20, 3), (15173, 1)
    X_val, y_val: (5045, 20, 3), (5045, 1)
    X_test, y_test: (5045, 20, 3), (5045, 1)

    e.g. X_train is all training windows        (15173, 20, 3)
    X_train[0] is the first 20 day window       (20, 3)
    X_train[0][0] is the features of the first day within the first window (3, )

feature_scaler.pkl and target_scaler.pkl: load using joblib (part of sklearn)

    Both files constains sklearn StandardScaler objects used to normalize the input and target values. Can be used to reverse the normalization using inverse_transform().

may need to "python3 -m pip install pandas numpy scikit-learn" if you dont have these libraries


# Model Description 
## Architecture
Our model is a stacked Gated Recurrent Unit (GRU) network (`model.py`, class `GRUModel`)

| Component | Details |
|---|---|
| Input | `(batch, 20, 3)`: per day, `open / prev close`, `close / prev close`, `(high - low) / prev close`, standardized with the training-set scaler |
| GRU | 2 layers, hidden size 64, `batch_first=True`, dropout 0.2 between layers |
| Readout | Final hidden state of the top GRU layer, then dropout (0.2) |
| Fully connected | `Linear(64, 1)` |
| Output | `(batch, 1)`: predicted standardized `next close / current close` |


# Ethical Considerations

Our model relies on historical S&P 500 data sourced from Finaeon. This dataset only contains macro-level market indices, so it has no personally identifiable information (PII), meaning there are no risks related to human subjects, privacy, or consent. We ensure our use of this data complies with relevant copyright and fair-use terms. However, from a fairness perspective, we acknowledge that historical financial data is not strictly neutral, as it intrinsically contains over a century of systemic economic disparities, market biases, and historical regulatory environments. A model trained on this data assumes future market behavior will mirror the past, which may fail during external macroeconomic shocks.

The real-world deployment of accurate financial prediction models poses some socioeconomic and security risks. From a socioeconomic standpoint, if deep learning models are misused by institutional investors, they can worsen wealth inequality by centralizing financial power among people with the computational resources to deploy them at scale. Furthermore, algorithmic trading creates substantial security and safety vulnerabilities: if mass automated systems react to a predicted trend, it can trigger huge automated sell-offs. These sell-offs can negatively impact the broader economy and harm retail investors.

To mitigate these possible harms, we will thoroughly document our model and dataset limitations to prevent misuse, explicitly stating that this model is designed strictly for academic research and must not be used as financial advice or deployed in a live trading environment.
