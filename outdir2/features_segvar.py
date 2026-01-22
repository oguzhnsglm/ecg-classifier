import numpy as np

X = np.load("X.npy", mmap_mode="r")  # (N, T, C)
N, T, C = X.shape

K = 10                 # segment sayısı
seg_len = T // K

segvar = np.zeros((N, C), dtype=np.float32)

for i in range(N):
    for c in range(C):
        seg_rms = []
        for k in range(K):
            s = X[i, k*seg_len:(k+1)*seg_len, c]
            seg_rms.append(np.sqrt(np.mean(s**2)))
        segvar[i, c] = np.std(seg_rms)

np.save("features_segvar.npy", segvar)
print("features_segvar shape:", segvar.shape)
