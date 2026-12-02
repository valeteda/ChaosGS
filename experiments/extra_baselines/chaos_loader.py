"""Data adapter for TimeGS (github.com/yixinwang1/TimeGS): the three segments of run_models.py, read separately so that no
window straddles the gaps between them (the training values are the first n of the training series; validation and
test follow other parts of the trajectory). Same interface as TimeGS's Dataset_Custom (features 'S', one channel):
the scaler is fitted on the training segment; time marks are zeros (the series have no calendar). Register it in TimeGS's
data_dict as 'chaos'; the model code is not changed.

root_path must hold tr.npy, va.npy, te.npy (float64).
"""
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


class Dataset_Chaos(Dataset):
    def __init__(self, args, root_path, flag='train', size=None, features='S', data_path='', target='OT', scale=True,
                 timeenc=0, freq='h', seasonal_patterns=None):
        self.args = args
        self.seq_len, self.label_len, self.pred_len = size
        self.scale = scale
        seg = {'train': 'tr', 'val': 'va', 'test': 'te'}[flag]
        tr = np.load(os.path.join(root_path, 'tr.npy')).reshape(-1, 1)
        x = np.load(os.path.join(root_path, f'{seg}.npy')).reshape(-1, 1)
        self.scaler = StandardScaler().fit(tr)
        data = self.scaler.transform(x) if scale else x
        self.data_x = self.data_y = data.astype(np.float32)
        self.data_stamp = np.zeros((len(data), 4), np.float32)

    def __getitem__(self, index):
        s_end = index + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        return (self.data_x[index:s_end], self.data_y[r_begin:r_end], self.data_stamp[index:s_end],
                self.data_stamp[r_begin:r_end])

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
