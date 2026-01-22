import numpy as np

X = np.load("X.npy", mmap_mode="r")

mean = X.mean(axis=1)
std  = X.std(axis=1)
mn   = X.min(axis=1)
mx   = X.max(axis=1)
ptp  = mx - mn
rms  = np.sqrt(np.mean(X**2, axis=1))

features_basic = np.concatenate([mean, std, mn, mx, ptp, rms], axis=1)
np.save("features_basic.npy", features_basic)

print("features_basic shape:", features_basic.shape)
