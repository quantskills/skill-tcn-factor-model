"""Index causal windows without allocating a full panel × window tensor."""
import numpy as np


class HistoryWindowDataset:
    def __init__(self, frame, values, ticker, date, window):
        if window < 1 or len(values) != len(frame):
            raise ValueError("Invalid history window or row count")
        ordered = frame[[ticker, date]].reset_index(drop=True).sort_values([ticker, date])
        self.order = ordered.index.to_numpy()
        self.end = np.argsort(self.order)
        lengths = ordered.groupby(ticker, sort=False, observed=True).size().to_numpy()
        self.start = np.repeat(np.cumsum(lengths) - lengths, lengths)
        self.values = values
        self.window = window

    def __len__(self):
        return len(self.order)

    def __getitem__(self, row):
        if not np.isscalar(row):
            from torch.utils.data import Subset
            return Subset(self, np.arange(len(self))[row])
        end = self.end[row]
        begin = max(self.start[end], end - self.window + 1)
        block = self.values[self.order[begin:end + 1]]
        out = np.zeros((self.window, self.values.shape[1]), dtype=np.float32)
        out[-len(block):] = block
        return out
