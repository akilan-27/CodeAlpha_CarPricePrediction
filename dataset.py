"""Retrieve a fixed CSV snapshot. Ignore line-ending differences across platforms."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/minakdr/Car-price-prediction-using-Stacking-ensemble-modeling-technique/1b3114f9779df7c748b232bb0a2fc428a661df25/car%20data.csv"
SHA256 = "832c7598186558099df1a88ab242a97917ad6d71a1ac71904ffde68f77303587"


def dataset():
    path = ROOT / "input.csv"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    normalized = data.replace(b"\r\n", b"\n").strip()
    if hashlib.sha256(normalized).hexdigest() != SHA256:
        raise ValueError("CSV differs from the documented snapshot. Check input.csv against URL.")
    if not path.exists():
        path.write_bytes(normalized + b"\n")
    return path


if __name__ == "__main__":
    print(dataset())
