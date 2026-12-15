import sys
import numpy as np
import pandas as pd

def decode(s):
    if not s:
        return np.array([], dtype=np.int64)
    r = np.array(s.split(), dtype=np.int64).reshape(-1, 2)
    return np.concatenate([np.arange(a, a + n) for a, n in r])

A, B = (pd.read_csv(f).iloc[:, 1].fillna("").map(decode) for f in sys.argv[1:3])
va = np.array([len(x) == 0 for x in A])
vb = np.array([len(x) == 0 for x in B])
both = [(a, b) for a, b in zip(A, B) if len(a) and len(b)]
d = np.array([2 * len(np.intersect1d(a, b)) / (len(a) + len(b)) for a, b in both])
ratio = np.array([len(b) / len(a) for a, b in both])

print(f"Vacías: A={va.sum()} B={vb.sum()} | solo A={(va & ~vb).sum()} solo B={(vb & ~va).sum()}")
print(f"Área B/A (mediana): {np.median(ratio):.2f}")
print(f"Dice entre A y B: media={d.mean():.3f} | muy distintas (<0.5): {(d < 0.5).sum()}")
