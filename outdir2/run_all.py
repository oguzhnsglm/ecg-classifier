import subprocess, sys

scripts = [
    "feature_analysis.py",
    "features_basic.py",
    "features_corr.py",
    "features_segvar.py",
    "combine_features.py",
]

for s in scripts:
    print("\n==============================")
    print("Running:", s)
    print("==============================")
    subprocess.check_call([sys.executable, s])

print("\nDONE ✅")
