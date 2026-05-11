from pathlib import Path
import pandas as pd

_COLUMNS = (
    ["engine_id", "cycle", "op1", "op2", "op3"]
    + [f"s{i}" for i in range(1, 22)]
)

_DEFAULT_DIR = Path(__file__).parent.parent / "data" / "raw" / "CMAPSSData"


def load_cmapss(
    subset: str = "FD001",
    data_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load one CMAPSS subset (FD001–FD004).

    Returns
    -------
    train, test, rul_test
        train  — full run-to-failure sequences, no RUL column yet
        test   — truncated sequences (all cycles up to last observed)
        rul_test — one-column DataFrame with ground-truth RUL per test engine
    """
    base = Path(data_dir) if data_dir else _DEFAULT_DIR

    def _read(name: str, cols: list[str] | None = None) -> pd.DataFrame:
        path = base / name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found.\nSee data/README.md for download instructions."
            )
        return pd.read_csv(path, sep=r"\s+", header=None, names=cols)

    train = _read(f"train_{subset}.txt", _COLUMNS)
    test = _read(f"test_{subset}.txt", _COLUMNS)
    rul = _read(f"RUL_{subset}.txt", ["RUL"])

    # Drop occasional trailing all-NaN columns produced by a trailing space
    train = train.dropna(axis=1, how="all")
    test = test.dropna(axis=1, how="all")

    return train, test, rul
