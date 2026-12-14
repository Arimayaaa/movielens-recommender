"""Download MovieLens 32M (Parquet mirror of the GroupLens release) into data/raw/.

Source: https://huggingface.co/datasets/valeriol29/MovieLens-32M
Original: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
History and Context. ACM TiiS 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
The data is under the GroupLens research licence and is not redistributed here.
"""
from pathlib import Path
import urllib.request

BASE = "https://huggingface.co/datasets/valeriol29/MovieLens-32M/resolve/main/"
FILES = ["movies.parquet", "links.parquet", "tags.parquet", "ratings.parquet"]
RAW = Path(__file__).resolve().parent / "raw"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW / name
        if target.exists():
            print(f"skip {name} (exists)")
            continue
        tmp = target.with_suffix(".part")
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(BASE + name, tmp)
        tmp.rename(target)
        print(f"  {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
