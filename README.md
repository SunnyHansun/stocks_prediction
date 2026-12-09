# stocks_prediction

# Introduction
This project aims to predict the next day's closing index value of the S&P 500 relative to the current day's closing index value using historical market data. We implement a Gated Recurrent Unit (GRU) Recurrent Neural Network model to capture long-term temporal relationships and complex non-linear patterns in the data. This architecture was chosen because GRU reduces vanishing gradients and performs computations more efficiently than Long Short-Term Memory (LSTM) models. 


# Model Description 
Our model is a stacked Gated Recurrent Unit (GRU) network (`model.py`, class `GRUModel`) implemented in PyTorch. It reads a window of the 20 most recent trading days and outputs a single number: the predicted (standardized) ratio `next close/current close`. Multiplying this ratio by the current day's closing index gives the predicted next-day closing index.

## Architecture

| Component | Details |
|---|---|
| Input | `(batch, 20, 3)`: per day, `open/prev close`, `close/prev close`, `(high - low) / prev close`, standardized with the training-set scaler |
| GRU | 2 layers, hidden size 32, `batch_first=True`, dropout 0.5 between layers |
| Readout | Final hidden state of the top GRU layer, then dropout (0.5) |
| Fully connected | `Linear(32, 1)` |
| Output | `(batch, 1)`: predicted standardized `next close/current close` |

## Model Diagram

```mermaid
flowchart TD
    A["Input window: 20 trading days x 3 features<br/>(open/prev close, close/prev close, (high-low)/prev close)"]
    A --> B["GRU layer 1 (input 3 → hidden 32)<br/>processes day 1 → day 20, one step at a time"]
    B -->|"hidden-state sequence (20 x 32)<br/>+ dropout 0.5 between layers"| C["GRU layer 2 (input 32 → hidden 32)<br/>processes day 1 → day 20"]
    C -->|"keep ONLY the final hidden state h_20 (32 values)"| D["Dropout (p = 0.5)"]
    D --> E["Fully connected: Linear(32 → 1)"]
    E --> F["Output: standardized next close / current close"]
    F --> G["target_scaler.inverse_transform → real ratio"]
```

## Forward Pass
The forward pass (`GRUModel.forward` from `model.py`) works as follows:

1. **Input.** A window `x` of shape `(20, 3)` (or `(batch, 20, 3)`) is fed in, one row per trading day.
2. **GRU layer 1.** For each day `t = 1, ..., 20`, the layer updates its hidden state `h_t` (32 numbers) from the day's features `x_t` and the previous hidden state `h_{t-1}`, using PyTorch's GRU equations:
   - Reset gate: `r_t = sigmoid(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)`. Controls how much of the previous state the model uses when proposing new information.
   - Update gate: `z_t = sigmoid(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)`. Controls how much of the old state to keep versus replace.
   - Candidate state: `n_t = tanh(W_in x_t + b_in + r_t * (W_hn h_{t-1} + b_hn))`
   - New hidden state: `h_t = (1 - z_t) * n_t + z_t * h_{t-1}`

   The initial hidden state `h_0` is all zeros.
3. **Dropout between layers.** The sequence of hidden states from layer 1 (`20 x 32`) goes through dropout (p = 0.5) before becoming the input of layer 2. This is active only during training.
4. **GRU layer 2.** Same equations as layer 1, but the input size is 32 (layer 1's hidden states) instead of 3.
5. **Readout.** Out of all 20 time steps, only the final hidden state of the top layer (`h_n[-1]`, 32 numbers) is kept, since it summarizes the entire 20-day window.
6. **Dropout and linear layer.** The final hidden state goes through dropout (p = 0.5, training only), then `Linear(32, 1)` to produce one scalar.
7. **Un-normalization.** The scalar is in standardized units, so `predict()` applies `target_scaler.inverse_transform` to get the predicted `next close/current close` ratio.


## Number of Parameters
The model has **9,921 trainable parameters**. They come from the GRU layers and the final linear layer. Dropout and the sliding window have no parameters.

Each GRU layer has 3 sets of weights (one each for the reset gate, update gate, and candidate state). For input size `n` and hidden size `h`, one layer has:
- input-to-hidden weights: `3 * h * n`
- hidden-to-hidden weights: `3 * h * h`
- two bias vectors (`b_i` and `b_h`): `2 * 3 * h`

| Layer | Calculation | Parameters |
|---|---|---:|
| GRU layer 1 (`n = 3`, `h = 32`) | `3·32·3` + `3·32·32` + `2·3·32` = 288 + 3,072 + 192 | 3,552 |
| GRU layer 2 (`n = 32`, `h = 32`) | `3·32·32` + `3·32·32` + `2·3·32` = 3,072 + 3,072 + 192 | 6,336 |
| Fully connected `Linear(32, 1)` | `32·1` weights + `1` bias | 33 |
| **Total** | | **9,921** |


## Final Hyperparameters
The values below are the result of the tuning process described in the **Training section**.

| Hyperparameter | Value |
|---|---|
| GRU layers | 2 |
| Hidden units per layer | 32 |
| Dropout | 0.5 |
| Optimizer | Adam |
| Learning rate | 0.0025 |
| Loss | Mean squared error (on standardized targets) |
| Epochs | 4 |
| Batch size | 1 (weights are updated after every window) |
| Input window | 20 trading days |

## Example Predictions on the Test Set
The two examples below are taken from the test set (2006 to October 2026). They are the windows with the lowest and highest squared error, respectively. The values are the model's output after un-normalization, i.e. the predicted `next close/current close`.

| | Predicted ratio | Actual ratio | Interpretation |
|---|---:|---:|---|
| **Successful example** | 1.000886 | 1.000885 | Predicted a +0.089% move. The actual move was +0.089%. |
| **Unsuccessful example** | 1.001248 | 0.880159 | Predicted a +0.125% move. The actual index fell about 12% in a single day. |




# Data
Our dataset consists of historical S\&P 500 price index data obtained from [Finaeon](https://librarysearch.library.utoronto.ca/nde/fulldisplay?context=L&vid=01UTORONTO_INST:UTORONTO_NDE&search_scope=UTL_AND_CI&tab=Everything&lang=en&docid=alma991106771515706196). The S\&P 500 is a stock market index that tracks the performance of 500 selected large publicly traded companies in the United States. The dataset can be downloaded by logging into Finaeon, navigating to the S&P 500 Composite Price Index and selecting the open, high, low, close data fields. Each record contains the date and the corresponding opening, highest, lowest, and closing index values. After downloading the original dataset, the processed data and scalers can be reproduced by running `python3 data_processing.py` which produces `data.npz`, `feature_scaler.pkl`, and `target_scaler.pkl`. 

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



# Results

## Evaluation Measure
We evaluate the model with the **mean squared error (MSE)** between the predicted and true next-day closing ratio, computed on the standardized target:

`MSE = (1/N) * sum_i (z_hat_i - z_i)^2`, where `z_i = (y_i - mean_train) / std_train`

Here `y_i` is the true ratio `next close / current close` and `z_hat_i` is the model output. We use MSE because the task is a regression problem and MSE is also the training loss, so training, validation, and test numbers are directly comparable.

How to read the numbers:
- Because the target is standardized with training-set statistics, a model that always predicts the training mean has a training MSE of exactly **1.0**. A training MSE near 1.0 therefore means the model fits the training data no better than a constant.
- The same reading holds only approximately for the validation and test sets, because their volatility differs from the training period.
- The training MSE is a running average taken during training with dropout active. Validation and test MSE are computed in evaluation mode.

## Quantitative Results
The final model has 2 GRU layers, 32 hidden units, dropout 0.5, and 9,921 trainable parameters. It was trained with Adam (learning rate 0.0025, batch size 1) for 4 epochs.

| Split | Period | Windows | MSE (standardized) |
|---|---|---:|---:|
| Training | 1930 to 1986 | 15,173 | 1.0141 |
| Validation | 1986 to 2006 | 5,045 | 0.9163 |
| Test | 2006 to October 2026 | 5,045 | 1.2147 |

The training MSE is the average over the fourth epoch, with dropout active.

- **Hyperparameter tuning.** Validation MSE varied very little across configurations (0.9155 to 0.9186 for every setting except a learning rate of 0.015, which gave 0.9266). The full tables are in the Training section.
- **Training curve.** Over 8 epochs, training MSE stayed between about 1.002 and 1.016 and validation MSE stayed between about 0.916 and 0.927, with no clear downward trend in either. Validation MSE was lowest at epoch 4 (0.9163, essentially tied with epoch 1) and did not improve in later epochs (0.9175 to 0.9193).
- **Reference constant.** A constant prediction of `z = 1` gives an MSE of 1.8854 on the validation set and 2.1751 on the test set. This constant corresponds to predicting a gain of about one standard deviation (roughly +1%) every day. It is a deliberately poor reference, so beating it says little about predictive skill.

## Qualitative Results
The table in the **Example Predictions on the Test Set** section shows the test windows with the lowest and highest squared error. Predicted values are after un-normalization.

| | Predicted ratio | Actual ratio |
|---|---:|---:|
| Lowest error | 1.000886 | 1.000885 |
| Highest error | 1.001248 | 0.880159 |

- In the first example, the model predicted a move of +0.089% and the actual move was +0.089%. In the second, it predicted +0.125%, but the index fell about 12% in a single day.
- The two predictions are close to each other even though the true ratios are far apart. Both are within about 0.1 percentage points of no change, while the standard deviation of the daily ratio in our data is about 1.1 percentage points (see Summary Statistics).
- The first example should not be read as evidence of skill. It is the best of 5,045 test windows, picked after the fact, and a model whose outputs barely vary will match some windows almost exactly by chance.

## Is This Performance Reasonable?
The model performs about as well as a near-constant predictor, and **we do not claim that it extracts predictive signal**. We believe this is a reasonable outcome for this problem:

1. **The problem is very hard.** In our data the average daily change is +0.03% (mean ratio 1.000297), about 38 times smaller than the daily standard deviation of 1.13%. Predicting no change and predicting the average daily change are practically the same prediction: using the full-dataset statistics from the Summary Statistics table, they differ by only about 0.0007 in standardized MSE. A model can only improve on these trivial predictors by finding structure beyond the drift, and we would expect such structure in daily returns to account for only a small fraction of the variance.
2. **Our results match this expectation.** Training MSE stays near 1.0 throughout tuning, so the model fits the training data about as well as a constant does.
3. **It is not overfitting.** The model is small (9,921 parameters for 15,173 training windows), and the lowest validation error was reached early and never improved.
4. **The outputs are nearly constant.** In the two examples above, predictions differ by only 0.04 percentage points even though the true ratios differ by 12%.
5. **The results are stable.** Validation MSE changes by only 0.001 to 0.003 across most configurations, and the only clear failure was the learning rate of 0.015.

**Hypotheses for why the model does not do better:**
- The signal-to-noise ratio of next-day returns is very low, so there may be little to learn.
- The inputs are only three features derived from open, high, low, and close, with no trading volume or external information.
- MSE is dominated by rare extreme days, such as the -12% example, that no price-history feature anticipates, so the cheapest way to lower MSE is to predict close to the mean.
- Market behavior changes across eras, so patterns in 1930 to 1986 need not hold later.
- Heavy regularization may push the model toward a constant. The largest dropout we tested (0.5) was also the best, and we stopped after 4 epochs.

A comparison against correctly standardized constant baselines, and against directional accuracy, would turn these hypotheses into evidence. We did not run these comparisons.


# Ethical Considerations

## Data Privacy and Consent
Our model relies on historical S&P 500 data sourced from Finaeon. This dataset only contains macro-level market indices, so it has no personally identifiable information (PII), meaning there are no risks related to human subjects, privacy, or consent. We ensure our use of this data complies with relevant copyright and fair-use terms. 

## Fairness and Bias in Historical Data
From a fairness perspective, we acknowledge that historical financial data is not strictly neutral, as it intrinsically contains over a century of systemic economic disparities, market biases, and historical regulatory environments. A model trained on this data assumes future market behavior will mirror the past, which may fail during external macroeconomic shocks.

## Socioeconomic Risks
From a socioeconomic standpoint, if deep learning models are misused by institutional investors, they can worsen wealth inequality by centralizing financial power among people with the computational resources to deploy them at scale. 

## Security and Market Stability Risks
Furthermore, algorithmic trading creates substantial security and safety vulnerabilities: if mass automated systems react to a predicted trend, it can trigger huge automated sell-offs. These sell-offs can negatively impact the broader economy and harm retail investors.

## Mitigation and Intended Use
To mitigate these possible harms, we will thoroughly document our model and dataset limitations to prevent misuse, explicitly stating that this model is designed strictly for academic research and must not be used as financial advice or deployed in a live trading environment.


# Authors
- Caroline Pechenik wrote the code for the backward pass, trained, and tuned hyperparameters of the GRU model. She evaluated the model on the test set and provided baseline model results for comparison. She inserted the training curve into the README file, and wrote the Training section to describe how the hyperparameters were tuned. In the report, she wrote the Abstract, Conclusion, half of the Related Work, and a paragraph in the Discussion for the comparison to the baseline.  
- Cindy Zheng completed the Results section of the README file and the Model Architecture, Model Architecture Figure, Results, Discussion, and Limitation sections of the report.
- Han-Sun Yoo wrote the code for the forward pass of the model. She wrote the model description and the ethical consideration of the README file. She also wrote the Ethical Considerations and contributed to writing the Related Work section of the report.
- Katherine Qin wrote the data pre-processing script, and completed the introduction and data section of the README file. She also wrote the data section in the report.

