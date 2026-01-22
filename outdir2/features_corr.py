import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np

X = np.load("X.npy", mmap_mode="r")
N, T, C = X.shape

corr_feats = []
for i in range(N):
    corr = np.corrcoef(X[i].T)   # (12,12)
    vals = corr[~np.eye(C, dtype=bool)]
    corr_feats.append([vals.mean(), vals.min(), vals.max()])

corr_feats = np.array(corr_feats, dtype=np.float32)
corr_feats = np.nan_to_num(corr_feats, nan=0.0, posinf=0.0, neginf=0.0)
np.save("features_corr.npy", corr_feats)

print("features_corr shape:", corr_feats.shape)
