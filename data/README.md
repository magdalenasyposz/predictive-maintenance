# Data

## Download

The raw dataset is **not tracked in git** (files are large and publicly available).

1. Go to the NASA Prognostics Data Repository:  
   <https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/>  
   → *CMAPSS Jet Engine Simulated Data*

   **Or** download directly from Kaggle (no login required for the dataset):  
   <https://www.kaggle.com/datasets/behrad3d/nasa-cmaps>

2. Unzip and place the files inside `data/raw/CMAPSSData/`:

```
data/raw/CMAPSSData/
├── train_FD001.txt
├── train_FD002.txt
├── train_FD003.txt
├── train_FD004.txt
├── test_FD001.txt
├── test_FD002.txt
├── test_FD003.txt
├── test_FD004.txt
├── RUL_FD001.txt
├── RUL_FD002.txt
├── RUL_FD003.txt
└── RUL_FD004.txt
```

This project uses **FD001** (single operating condition, HPC degradation fault mode).

## File format

Space-separated, no header. Columns (in order):

| # | Name | Description |
|---|------|-------------|
| 1 | engine_id | Engine unit number |
| 2 | cycle | Operational cycle |
| 3–5 | op1, op2, op3 | Operational settings |
| 6–26 | s1 – s21 | Sensor measurements |

Training files contain full run-to-failure sequences.  
Test files contain truncated sequences (predict RUL at the last observed cycle).  
`RUL_*.txt` contains one ground-truth RUL value per test engine.
