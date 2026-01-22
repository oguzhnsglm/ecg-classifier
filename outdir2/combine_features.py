import numpy as np

F_basic = np.load("features_basic.npy")
F_corr  = np.load("features_corr.npy")
F_seg   = np.load("features_segvar.npy")

X_feat = np.concatenate([F_basic, F_corr, F_seg], axis=1)
np.save("X_features.npy", X_feat)

print("Final feature matrix shape:", X_feat.shape)
