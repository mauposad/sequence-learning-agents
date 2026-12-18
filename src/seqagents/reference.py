"""The original lab notebook's recorded outputs, for the replication check.

Two differences in the notebook's setup to keep in mind when comparing:

* The notebook called ``imdb.load_data`` without ``num_words``, so ~10% of review tokens had
  ids >= 5000 while the embedding had 5000 rows. On the GPU it ran on, those lookups
  silently return zero vectors (on a CPU they raise). This repository uses
  ``num_words=5000`` (rare words -> the OOV token 2), the encoding the notebook's own
  ``review_sentiment`` tool assumes.
* FRED has since rebased IPG2211A2N, so index-unit errors (MSE) differ by a constant factor
  from today's vintage; R² is scale-free and comparable. See ``data/fred/README.md``.
"""

NOTEBOOK = {
    "text": {
        # final-epoch validation accuracy and validation AUC (the notebook labels it "Test AUC")
        "models": {
            "rnn": {"auc": 0.7911, "accuracy": 0.7204},
            "lstm": {"auc": 0.9377, "accuracy": 0.8664},
            "lstm_l2": {"auc": 0.9374, "accuracy": 0.8516},
        },
        "val_accuracy_by_epoch": {
            "rnn": [0.6364, 0.6204, 0.6698, 0.6936, 0.7204],
            "lstm": [0.8630, 0.8744, 0.8674, 0.8672, 0.8664],
            "lstm_l2": [0.8438, 0.8666, 0.8674, 0.8706, 0.8516],
        },
        "val_loss_by_epoch": {
            "rnn": [0.6273, 0.7118, 0.7935, 1.1797, 1.4600],
            "lstm": [0.3334, 0.3185, 0.3193, 0.3198, 0.3329],
            "lstm_l2": [0.3898, 0.3457, 0.3542, 0.3452, 0.3988],
        },
        "params": {"rnn": 181_665, "lstm": 186_579, "lstm_l2": 186_579},
    },
    "series": {
        "n_months": 408,
        "windows": {"train": 252, "val": 64, "test": 79},
        # ARIMA scored on every month after the 64% fitting cut (the notebook's first print)
        "arima_after_fit_cut": {"mse": 10.7568, "r2": 0.8872},
        "arima_params": 4,
        # the notebook's comparison table: index units, aligned with the NN windows
        "models": {
            "arima": {
                "val": {"mse": 10.3719, "r2": 0.8827},
                "test": {"mse": 10.9431, "r2": 0.8881},
            },
            "rnn": {"val": {"mse": 11.4646, "r2": 0.8703}, "test": {"mse": 14.8034, "r2": 0.8486}},
            "lstm": {"val": {"mse": 13.8709, "r2": 0.8431}, "test": {"mse": 13.3866, "r2": 0.8631}},
        },
        "final_val_mse_scaled": {"rnn": 0.0041, "lstm": 0.0050},
        "params": {"rnn": 755, "lstm": 2_939},
    },
    "shuffle": {
        "text_lstm_val_auc": {"original": 0.9377, "shuffled": 0.9299},
        "series_lstm_val_r2": {"original": 0.8431, "shuffled": -0.2938},
        "series_lstm_test_r2": {"original": 0.8631, "shuffled": -0.4326},
    },
    "agent": {
        "tool_calls": {
            "review_sentiment('This movie was was outright terrible')": 0.1517,
            "forecast_next_month()": 115.1818,  # January 2024, in the notebook's index vintage
        },
        "transcripts": [
            {
                "prompt": "Here is a short movie request. Do you think it is positive? "
                "This movie was terrible. Would never watch again",
                "reply": "No, this review is not positive. The sentiment model estimates only "
                "about a 42.2% probability of it being positive, classifying it as negative.",
            },
            {
                "prompt": "What will my utility output be for next month?",
                "reply": "The forecasted utility output for next month (January 2024) is "
                "approximately 115.18 index units.",
            },
            {
                "prompt": "This summer's heat wave was awful. What should utilites expect next "
                "month?",
                "reply": "Based on the forecasting model (Model B2), utilities can expect an "
                "index value of approximately 115.18 for next month (January 2024).",
            },
        ],
    },
}
