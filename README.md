# stocks_prediction

# Introduction
This project aims to predict the next day's closing index value of the S&P 500 relative to the current day's closing index value using historical market data. We implement a Gated Recurrent Unit (GRU) Recurrent Neural Network model to capture long-term temporal relationships and complex non-linear patterns in the data. This architecture was chosen because GRU reduces vanishing gradients and performs computations more efficiently than Long Short-Term Memory (LSTM) models. 

# Data
Our dataset consists of historical S\&P 500 price index data obtained from Finaeon. The S\&P 500 is a stock market index that tracks the performance of 500 selected large publicly traded companies in the United States. This dataset contains the date, opening, closing, highest, and lowest index values. 

## Summary Statistics
| Statistic | Value |
|---|---:|
| Data Time Step | Daily |
| Number of input features | 3 |
| Sliding window size | 20 trading days |
| Total samples before windowing | 25,320 |
| Training samples | 15,173 |
| Validation samples | 5,045 |
| Testing samples | 5,045 |
| Total samples after windowing | 25,263 |

| Statistic | Relative Open | Relative Close | Relative High-Low | Target |
|---|---:|---:|---:|---:|
| Count | 25320 | 25320 | 25320 | 25320 |
| Mean | 1.000072 | 1.000297 | 0.014390 | 1.000297 |
| Std. Dev. | 0.003412 | 0.011315 | 0.010732 | 0.011315 |
| Min | 0.925331 | 0.795331 | 0.000000 | 0.795331 |
| 25% | 1.000000 | 0.995601 | 0.008221 | 0.995601 |
| Median | 1.000000 | 1.000468 | 0.012951 | 1.000468 |
| 75% | 1.000000 | 1.005287 | 0.018103 | 1.005287 |
| Max | 1.047841 | 1.165954 | 0.204705 | 1.165954 |

The summary statistics in the second table were obtained using the pandas `describe()` function before Z-score normalization. The mean relative open and relative close values are both close to 1, indicating small changes between trading days. The relative closing index has a higher standard deviation than the relative opening index, which indicates that the market tends to change more over an entire trading day than overnight. 

## Data Preprocessing
1. Convert the dates and index values to appropriate datetime and numeric data types, and sort the data chronologically.

2. Remove all observations before January 2, 1930 to exclude earlier records containing identical indexing data values and ensure a consistent daily data frequency. 

3. Construct three input features: relative opening index, relative closing index, and relative daily high-low difference. 

   - Relative opening index: Today's open / Previous day's close
   - Relative closing index: Today's close / Previous day's close
   - Relative daily high-low difference: (Today's high - Today's low) / Previous day's close

   Since historical index values vary significantly in magnitude across different time periods, all three features are calculated relative to the previous trading day's closing index. This reduces the differences in scale and allows the model to focus on market movements rather than absolute index values. 

   The target variable is constructed by dividing the next trading day's closing index by the current trading day's closing index.

4. Remove rows containing missing or non-finite feature or target values (e.g. NaN or inf) resulting from missing data, shifting operations, or division by zero.

5. Split the data chronologically into 60/20/20 for training/validation/testing sets. The data was split chronologically to prevent data leakage where future data points might be in the training set. The split of 60/20/20 was chosen because this ratio provides a decent amount of data for training while keeping sufficient data for hyperparameter tuning and final model evaluations.   

6. Apply Z-score normalization using scikit-learn's `StandardScaler` to standardize the input and target data. Separate scalars, `feature_scaler` and `target_scaler`, are used for the input features and the target variable. The formula used is `z = (x - mean_train) / std_train`. To prevent data leakage, the mean and standard deviation were calculated only from the training set and used to transform the training, validation, and testing sets.

7. Use the sliding window approach with a window size of 20 and stride of 1 to construct samples for each dataset. Each input sample contains the three features from 20 consecutive trading days. The corresponding target is the closing index of the next day divided by the closing index of the last day in the window. This results in each input sample having a shape of (20, 3), where each row represents one trading day, and each column represent the three features discussed above. 


# Model Description 
Our model is a stacked Gated Recurrent Unit (GRU) network (`model.py`, class `GRUModel`) implemented in PyTorch. It reads a window of the 20 most recent trading days and outputs a single number: the predicted (standardized) ratio `next close / current close`. Multiplying this ratio by the current day's closing index gives the predicted next-day closing index.

## Architecture

| Component | Details |
|---|---|
| Input | `(batch, 20, 3)`: per day, `open / prev close`, `close / prev close`, `(high - low) / prev close`, standardized with the training-set scaler |
| GRU | 2 layers, hidden size 32, `batch_first=True`, dropout 0.5 between layers |
| Readout | Final hidden state of the top GRU layer, then dropout (0.5) |
| Fully connected | `Linear(32, 1)` |
| Output | `(batch, 1)`: predicted standardized `next close / current close` |

# Training
We focused on tuning the following hyperparameters: the number of layers, the number of hidden units, the dropout percentage, the learning rate of gradient descent, and the number of epochs for training. While we recognize that the input sequence length could also be tuned, we decided to keep this parameter fixed as a user of this model could input a variable sequence length, and ideally, the model should be able to perform well. Thus, we focused on tuning the hyperparameters that can help the model perform well no matter the sequence length. 

We started off by varying the layer size and keeping the other hyperparameters fixed. We tested 1 and 2 layers, but not more, to preserve computational efficiency. The model with two layers had a lower validation error. 

| Number of Layers | Validation MSE | 
|---|---|
| 1 | 0.9182030967096272 |
| 2 | 0.9178690737772469 |

Next, we varied the number of hidden units while keeping the layer size 2. The model with 32 units per layer had the lowest validation error.

| Number of Hidden Units | Validation MSE | 
|---|---|
| 12 | 0.9181608932789971 |
| 32 | 0.9168429317511728 |
| 64 | 0.9178690737772469 |

After that, keeping the hidden units at 32 and the layer size at 2, we tried different dropout rates. The dropout of 0.5 produced the lowest validation error. 

| Dropout | Validation MSE | 
|---|---|
| 0.1 | 0.9180356700361073 |
| 0.2 | 0.9168429317511728 |
| 0.3 | 0.9178014302707359 |
| 0.4 | 0.9174218039901418 |
| 0.5 | 0.9156705930168723 |

In previous hyperparameter tests, the learning rate was fixed at 0.001, so we experimented with other learning rates both less than and greater than 0.001, while keeping the other hyperparameters fixed to the best we found so far. The learning rate 0.0025 outperformed 0.001, so we kept it. 

| Learning Rate | Validation MSE | 
|---|---|
| 0.0005 | 0.9185960596046383 |
| 0.001 | 0.9156705930168723 |
| 0.0025 | 0.9154871277523691 |
| 0.015 | 0.9265645573535707 |

Rather than explicitly trying different epoch numbers, we implemented early stopping. We let the training loop run for 8 epochs, and plotted the training and validation errors after each epoch. We noted that after epoch 4, the validation error slowly goes on an upward trend after hitting the minimum, so we chose 4 epochs for the final model. The trainingcurve.png is a photo of the training and validation error curves (note that the final model stops early at epoch 3 on the graph with zero-based indexing).

![Training and validation curve of the model with tuned hyperparameters, used to determine early stopping.](trainingcurve.png)

Therefore, the final model trains with 4 epochs, uses a learning rate of 0.0025, has a dropout rate of 0.5, contains 2 layers, and 32 hidden units in each layer. 

# Ethical Considerations

Our model relies on historical S&P 500 data sourced from Finaeon. This dataset only contains macro-level market indices, so it has no personally identifiable information (PII), meaning there are no risks related to human subjects, privacy, or consent. We ensure our use of this data complies with relevant copyright and fair-use terms. However, from a fairness perspective, we acknowledge that historical financial data is not strictly neutral, as it intrinsically contains over a century of systemic economic disparities, market biases, and historical regulatory environments. A model trained on this data assumes future market behavior will mirror the past, which may fail during external macroeconomic shocks.

The real-world deployment of accurate financial prediction models poses some socioeconomic and security risks. From a socioeconomic standpoint, if deep learning models are misused by institutional investors, they can worsen wealth inequality by centralizing financial power among people with the computational resources to deploy them at scale. Furthermore, algorithmic trading creates substantial security and safety vulnerabilities: if mass automated systems react to a predicted trend, it can trigger huge automated sell-offs. These sell-offs can negatively impact the broader economy and harm retail investors.

To mitigate these possible harms, we will thoroughly document our model and dataset limitations to prevent misuse, explicitly stating that this model is designed strictly for academic research and must not be used as financial advice or deployed in a live trading environment.
