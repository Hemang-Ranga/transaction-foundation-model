import os
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
from pathlib import Path

root = Path(__file__).resolve().parent.parent
print("Repository root:", root)

for sub in ["data", "data_ieee", "data_harvested", "models"]:
    p = root / sub
    if p.exists():
        files = list(p.glob("**/*"))
        print(f"\nDirectory {sub} exists ({len(files)} items):")
        for f in files[:20]:
            print(" ", f.relative_to(root), f"({f.stat().st_size / 1e6:.2f} MB)" if f.is_file() else "[dir]")
    else:
        print(f"\nDirectory {sub} DOES NOT exist.")

