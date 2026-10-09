"""Leakage audit: do any of the 100 validation layouts appear in the 89,600-sample training subset?
Fingerprint = sorted rounded area-target vector (n>=21 random dims -> collision ~ only if identical)."""
import glob, sys
import torch

sys.path.insert(0, "/home/almalinux/Learning/CAD/FloorSet")
from litetestLoader import FloorplanDatasetLiteTest

def fp(a):
    return tuple(sorted(round(float(x), 3) for x in a))

val = FloorplanDatasetLiteTest("/home/almalinux/Learning/CAD/FloorSet")
val_fps = {}
for i in range(len(val)):
    area = val[i]['input'][0]
    a = area[area != -1]
    val_fps[fp(a)] = i
print(f"validation: {len(val_fps)} unique fingerprints")

files = sorted(glob.glob("/home/almalinux/Learning/CAD/FloorSet/LiteTensorDataSubset/floorset_lite/worker_*/*.th"))
train_fps, cnt, dup = set(), 0, 0
for f in files:
    C = torch.load(f, weights_only=False)
    for li in range(len(C[0])):
        area = C[0][li][:, 0]
        a = area[area > 0]
        if len(a) == 0:
            continue
        h = fp(a)
        cnt += 1
        if h in train_fps:
            dup += 1
        train_fps.add(h)
overlap = val_fps.keys() & train_fps
print(f"training: {cnt} layouts, {len(train_fps)} unique, {dup} intra-train duplicate fps")
print(f"OVERLAP validation∩training: {len(overlap)}")
if overlap:
    for h in list(overlap)[:5]:
        print("  leaked val case:", val_fps[h])
