"""Downloads Binance futures order book data from the Crypto LOB Stream dataset (Hugging Face).

Two layouts (as of 2026-12-13):
  * legacy monthly:  {table}/binance/{asset}/YYYY-MM.parquet          (Binance spot, Jun-Aug 2026)
  * daily:           v2/{table}/{exchange}/{asset}/YYYY-MM-DD.parquet  (all venues, incl. binance_futures)
Both land in data/raw/{table}/{exchange}/{asset}/ without the "v2/" prefix.

    python -m src.data.download --list
    python -m src.data.download --dates 2026-12-12            # one day
    python -m src.data.download --dates 2026-12               # a whole month
    python -m src.data.download --exchange binance --dates 2026-07   # legacy spot month"""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, hf_hub_download

from src.config import ASSET, EXCHANGE, HF_REPO, RAW_DIR, TABLES


def list_remote_files(exchange: str = EXCHANGE, asset: str = ASSET, tables=TABLES) -> list[str]:
    """Return dataset file paths for the given exchange/asset/tables."""
    files = HfApi().list_repo_files(HF_REPO, repo_type="dataset")
    keep = []
    for f in files:
        parts = PurePosixPath(f).parts
        if parts and parts[0] == "v2":
            parts = parts[1:]
        if len(parts) == 4 and parts[0] in tables and parts[1] == exchange and parts[2] == asset and f.endswith(".parquet"):
            keep.append(f)
    return sorted(keep, key=lambda f: PurePosixPath(f).name)


def local_path(remote: str):
    """data/raw/{table}/{exchange}/{asset}/{file}, without the v2/ prefix."""
    parts = PurePosixPath(remote).parts
    if parts[0] == "v2":
        parts = parts[1:]
    return RAW_DIR.joinpath(*parts)


def select_dates(files: list[str], dates: list[str] | None) -> list[str]:
    """Keep files whose name starts with one of the prefixes (YYYY-MM or YYYY-MM-DD)."""
    if not dates:
        return files
    return [f for f in files if any(PurePosixPath(f).name.startswith(d) for d in dates)]


def download(dates: list[str] | None, exchange: str = EXCHANGE, asset: str = ASSET, tables=TABLES) -> list[str]:
    files = select_dates(list_remote_files(exchange, asset, tables), dates)
    if not files:
        raise SystemExit(f"No files found for {exchange}/{asset} dates={dates}. Try --list.")
    out = []
    for f in files:
        dest = local_path(f)
        if dest.exists():
            print(f"already have {dest}")
            out.append(str(dest))
            continue
        print(f"downloading {f} ...", flush=True)
        tmp = hf_hub_download(HF_REPO, f, repo_type="dataset", local_dir=RAW_DIR / "_hf")
        dest.parent.mkdir(parents=True, exist_ok=True)
        Path(tmp).replace(dest)
        out.append(str(dest))
    print(f"done: {len(out)} files in {RAW_DIR}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dates", "--months", nargs="*", dest="dates",
                   help="YYYY-MM or YYYY-MM-DD prefixes to fetch (default: all available)")
    p.add_argument("--tables", nargs="*", default=list(TABLES))
    p.add_argument("--exchange", default=EXCHANGE)
    p.add_argument("--asset", default=ASSET)
    p.add_argument("--list", action="store_true", help="only list available files")
    a = p.parse_args()
    if a.list:
        files = list_remote_files(a.exchange, a.asset, tuple(a.tables))
        for f in files:
            print(f)
        if not files:
            print(f"nothing for {a.exchange}/{a.asset}")
        return
    download(a.dates, a.exchange, a.asset, tuple(a.tables))


if __name__ == "__main__":
    main()
