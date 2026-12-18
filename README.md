# Do Sequence Models Need the Sequence?

[![CI](https://github.com/mauposad/sequence-learning-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/mauposad/sequence-learning-agents/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mauposad/sequence-learning-agents/blob/main/notebooks/train_on_colab.ipynb)

**[View the interactive report →](https://mauposad.github.io/sequence-learning-agents/)**

A university lab trained recurrent networks on two sequence tasks: IMDB review sentiment and monthly
US electricity output (FRED `IPG2211A2N`). It compared them with ARIMA, shuffled their inputs to see
what order is worth, and handed the models to an LLM agent as LangChain tools. This repository rebuilds
the lab as a tested, reproducible pipeline. It then runs the controls the lab skipped: seed repeats, an
order-free text baseline, naive forecasts, and a fix for a bug in the text RNN.

## TL;DR

**Reviews** (20,000 train / 5,000 validation / 25,000 test reviews, 5 epochs, 5 seeds)

| Model | Params | Val AUC | Test AUC | Val AUC, 5 seeds | Lab notebook (val AUC) |
|---|---:|---:|---:|---:|---:|
| A1 · SimpleRNN | 181,665 | 0.714 | 0.704 | 0.754 ± 0.093 | 0.791 |
| A2 · LSTM | 186,579 | **0.941** | **0.939** | 0.936 ± 0.005 | 0.938 |
| A3 · LSTM + L2 | 186,579 | 0.940 | 0.936 | 0.933 ± 0.005 | 0.937 |
| *SimpleRNN + sigmoid (extension)* | 181,665 | 0.813 | 0.818 | 0.884 ± 0.043 | — |
| *Bag of words + logistic regression (extension)* | 5,001 | 0.932 | 0.922 | deterministic | — |

**Electricity** (408 months, 1990–2023; one-step-ahead forecasts; test = 79 months from 2017-05)

| Model | Params | Val R² | Test R² | Test R², 10 seeds (range) | Lab notebook (test R²) |
|---|---:|---:|---:|---:|---:|
| ARIMA(1,1,1)(0,1,1)12 | 4 | **0.883** | **0.888** | — | 0.888 |
| B1 · SimpleRNN | 755 | 0.873 | 0.843 | 0.853 (0.833 to 0.869) | 0.849 |
| B2 · LSTM | 2,939 | 0.807 | 0.753 | 0.798 (0.689 to 0.839) | 0.863 |
| *Seasonal naive, same month last year (extension)* | 0 | 0.805 | 0.807 | — | — |
| *Persistence, last month (extension)* | 0 | -0.009 | -0.038 | — | — |

*Lab architectures and budgets: an embedding plus one 26-unit recurrent layer, 5 epochs for reviews and
200 for electricity. Seed 2027 for the main run. Full run on a Colab T4 GPU in 22 minutes. FRED has
rebased the index since the lab, so errors in index units are not comparable with the notebook. R² is.*

**Key findings**

1. **The replication holds, with one exception.** The text LSTM scores 0.941 validation AUC (notebook
   0.938) and ARIMA a test R² of 0.888 (notebook 0.888). The electricity LSTM is the exception. The
   notebook's 0.863 test R² is above all 10 seeds here (0.689 to 0.839), so seeds alone don't explain
   that gap.
2. **Part of the text RNN's deficit was a bug.** Model A1 has a linear output but is trained with binary
   cross-entropy, which expects a probability. Restoring the sigmoid raises validation AUC by +0.130 on
   average over 5 seeds, and all 5 improve. The LSTM still leads the fixed RNN by +0.052.
3. **L2 neither helps nor hurts. The lab saw seed noise.** Across 5 paired seeds the LSTM without L2
   leads by +0.003 AUC, against ±0.005 at two standard errors. A sweep over 5 strengths spans 0.005 in
   mean AUC. The notebook's write-up treated its single-seed gap of +0.0003 as a real effect.
4. **Word order is not what makes sentiment learnable.** The bag-of-words model sees which words occur
   in the same 200-token window, in no order, and reaches 0.932 validation AUC: only 0.003 below the
   LSTM's seed mean. Shuffling a review's words costs the LSTM just 0.013 AUC. On electricity, shuffling
   the 12 input months drops the LSTM's test R² to -0.611 (seed mean). Order matters there.
5. **No network beat ARIMA.** None of the 20 network trainings (2 architectures × 10 seeds) beat ARIMA's
   test MSE. ARIMA has 4 parameters. Repeating last year's value scores R² 0.807. All 10 SimpleRNN seeds
   and 7 of 10 LSTM seeds beat that.
6. **The simple RNN beats the LSTM on the test months in every seed.** The SimpleRNN has the lower test
   MSE in 10 of 10 seeds. In the notebook it won on validation but lost on test.
7. **Punctuation changes the agent's sentiment tool.** The lab's tool tokenizes with `split()`, so
   "terrible." and "again" with punctuation attached fall outside the IMDB vocabulary. The LSTM then
   scores *"This movie was terrible. Would never watch again"* at 0.432 instead of 0.185. The notebook's
   agent reported "about 42%" for this review.

> **Caveat.** The electricity test set is one 79-month period. R² differences of a few hundredths are
> within what a different period would change. GPU kernels are not bit-for-bit deterministic.
> The agent's live transcripts were not rerun here, because the run had no Gemini API key. The report
> shows the notebook's transcripts next to the tool checks recomputed on this run's models.

## Results

<p align="center">
  <img src="reports/figures/text_models.png" width="760" alt="Validation AUC per review model: seed 2027, other seeds and the notebook's value">
</p>

<p align="center">
  <img src="reports/figures/series_models.png" width="760" alt="Test R² per electricity model: ARIMA, SimpleRNN, seasonal naive and LSTM, with seeds and the notebook's values">
</p>

<details>
<summary><b>Learning curves, L2 sweep, shuffling and forecasts</b></summary>

<img src="reports/figures/text_learning_curves.png" alt="Validation AUC and loss over 15 epochs for the four review networks, with the lab's 5-epoch stop marked">
<img src="reports/figures/l2_sweep.png" alt="LSTM validation AUC for five L2 strengths, mean ± 1 SD over 3 seeds">
<img src="reports/figures/shuffle_effect.png" alt="Validation AUC and test R² before and after shuffling the input order">
<img src="reports/figures/series_forecasts.png" alt="Actual electricity output and one-month-ahead forecasts from ARIMA, SimpleRNN and LSTM over the test period">
<img src="reports/figures/series_learning_curves.png" alt="Electricity networks' validation MSE over 200 epochs">

</details>

## Data

- **Reviews.** [IMDB](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011), 25,000
  training and 25,000 test reviews, balanced. Downloaded via `keras.datasets` on the first run. Words
  outside the 5,000 most frequent become the out-of-vocabulary token, and reviews are cut or padded to
  their last 200 tokens.
- **Electricity.** FRED [`IPG2211A2N`](https://fred.stlouisfed.org/series/IPG2211A2N): industrial
  production of electric and gas utilities, monthly, not seasonally adjusted. It is public domain.
  A snapshot is committed in [`data/fred/`](data/fred/) so runs are reproducible, with a vintage note.

## Pipeline

```mermaid
flowchart LR
    A[ingest<br/><sub>download + validate</sub>] --> B[eda<br/><sub>stats + figures</sub>]
    B --> C[train<br/><sub>lab models · seeds · L2 sweep · ARIMA · baselines · shuffles</sub>]
    C --> D[report<br/><sub>static HTML</sub>]
    C --> G[agent<br/><sub>optional · LangChain tools</sub>]
    G --> D
    B -.-> E[(reports/eda.json<br/>figures/eda/)]
    C -.-> R[(reports/results.json<br/>figures/)]
    G -.-> J[(reports/agent.json)]
    D -.-> H[(docs/index.html)]
```

Every fit is cached on disk under a hash of its model, hyperparameters, data fingerprint and seed. An
interrupted run resumes where it stopped. Adding an experiment to
[`configs/pipeline.toml`](configs/pipeline.toml) trains only the new piece. The agent stage reloads the
cached LSTM weights. Its tool checks need no API key. The live agent uses any LangChain chat model
(Gemini by default) and reads the key from `GEMINI_API_KEY`.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mauposad/sequence-learning-agents.git
cd sequence-learning-agents
make install          # .venv + pip install -e ".[dev]"

make quick            # smoke run of every stage on a subsample (minutes, CPU)
make pipeline         # full run: ~22 min on a T4 GPU, a few hours on a laptop CPU
make install-agent && GEMINI_API_KEY=... make agent   # optional agent stage
```

Or drive the CLI directly:

```bash
seqagents                          # all stages
seqagents train report             # selected stages
seqagents all --quick              # smoke run
seqagents all --cache-dir /path    # keep the fit cache elsewhere (e.g. Google Drive)
```

### Run it on a free GPU

[`notebooks/train_on_colab.ipynb`](notebooks/train_on_colab.ipynb) runs the same pipeline on Colab.
Open it with the badge above, keep the T4 runtime and choose **Run all**. It stops early if TensorFlow
can't see the GPU. The fit cache lives in your Google Drive, so after a disconnect a rerun resumes
where it stopped. Results land in `MyDrive/seqagents/output/`.

## Project structure

```
├── configs/pipeline.toml        # seed, splits, epochs, seeds, L2 grid, agent model
├── data/fred/                   # committed FRED snapshot + vintage note
├── src/seqagents/
│   ├── data.py                  # IMDB loading/padding, tokenizer, FRED series, windows, splits
│   ├── models.py                # the lab's RNN/LSTM builder, bag-of-words baseline
│   ├── experiments.py           # model specs, fit cache, seeded fit-and-score, shuffles
│   ├── baselines.py             # ARIMA one-step forecasts, persistence, seasonal naive
│   ├── metrics.py               # AUC/accuracy, MSE/R², seed summaries, paired differences
│   ├── agent.py                 # LangChain tools (lab + fixed), prompts, agent runner
│   ├── reference.py             # the original notebook's numbers, for comparison
│   ├── plots.py                 # matplotlib figures
│   ├── config.py · cli.py       # TOML → typed config; `seqagents` entry point
│   └── pipeline/                # ingest · eda · train · agent · report stages
├── notebooks/train_on_colab.ipynb
├── tests/                       # pytest on tiny synthetic data, no download needed
├── reports/                     # committed results.json, agent.json, eda.json, figures
└── docs/                        # generated static report (GitHub Pages)
```

## Testing

```bash
make test    # 51 tests: data loading (matches keras.datasets), parameter counts vs the
             # notebook, cache keys, ARIMA and baselines, agent tools with a fake LLM,
             # report gating, and an end-to-end pipeline run
make lint    # ruff check + ruff format --check
```

CI runs both on every push.

## Next steps

- **Early stopping.** Stop on validation AUC or MSE instead of a fixed epoch budget. The text LSTM
  peaks at epoch 2.
- **Rolling-origin evaluation** for electricity, so the ARIMA-vs-network comparison rests on more
  than one test period.
- **Stronger text models.** Try pretrained embeddings or a small transformer, measured against the
  bag-of-words baseline.
- **Exogenous inputs.** Temperature drives electricity demand, and it is what the lab's agent was
  actually asked about.

## License

[MIT](LICENSE). IMDB reviews: Maas et al. (2011), via Keras. FRED `IPG2211A2N`: Board of Governors of
the Federal Reserve System, public domain.
