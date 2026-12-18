# FRED snapshot: IPG2211A2N

Industrial Production: Electric and gas utilities (NAICS 2211), index, monthly, not
seasonally adjusted. Source: Board of Governors of the Federal Reserve System, via FRED
(<https://fred.stlouisfed.org/series/IPG2211A2N>). Public domain; cite as the source above.

- `IPG2211A2N.csv` was downloaded on 2026-12-17 (last observation 2026-11). The pipeline
  uses 1990-01 to 2023-12, as the lab did; January 2024 is the "next month" the agent's
  forecasting tool predicts, and the snapshot provides its actual value.
- The snapshot is committed because FRED revises and rebases this index. The lab's numbers came
  from an earlier vintage: its errors in index units (MSE) are about 1.13x today's, while its
  R² values match to 3 decimals, so the old index is roughly today's scaled by 1.06. Compare
  R² (scale-free), not MSE, with the notebook.
