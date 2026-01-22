import numpy as np

y = np.load("y.npy")
classes, counts = np.unique(y, return_counts=True)

print("Etiket Dağılımı:")
for c, n in zip(classes, counts):
    print(f"Class {c}: {n} (%{100*n/len(y):.1f})")
import numpy as np

X = np.load("X.npy", mmap_mode="r")

print("\nVeri Kalitesi Kontrolü")
print("NaN var mı:", np.isnan(X[:200]).any())
print("Inf var mı:", np.isinf(X[:200]).any())

rms = np.sqrt(np.mean(X**2, axis=1))  # (N,12)
print("Lead bazında sıfıra yakın enerji oranı:")
print((rms < 1e-6).mean(axis=0))
