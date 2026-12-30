from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_experiment import build_history_tensor


def test_history_is_causal_and_grouped_by_ticker():
    frame = pd.DataFrame(
        {
            "ticker": ["A", "A", "B", "B"],
            "date": [2, 1, 1, 2],
        }
    )
    values = np.array([[20.0], [10.0], [30.0], [40.0]], dtype="float32")

    result = build_history_tensor(frame, values, "ticker", "date", window=2)

    from src.history import HistoryWindowDataset
    indexed = HistoryWindowDataset(frame, values, "ticker", "date", 2)
    np.testing.assert_array_equal(np.stack([indexed[j] for j in range(len(indexed))]), result)
    selected = indexed[np.array([True, False, False, True])]
    np.testing.assert_array_equal(np.stack(list(selected)), result[[0, 3]])
    np.testing.assert_allclose(
        result[:, :, 0],
        np.array(
            [
                [10.0, 20.0],
                [0.0, 10.0],
                [0.0, 30.0],
                [30.0, 40.0],
            ],
            dtype="float32",
        ),
    )
