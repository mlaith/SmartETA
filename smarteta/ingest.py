"""Stage 1 - ingest: download the raw TLC files (skips files already present)."""
import sys
import urllib.request

from smarteta.config import RAW, ZONE_FILE, load_params, raw_trip_file


def download(url: str, dest) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {dest.name}")
        return
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def main() -> None:
    p = load_params()["data"]
    RAW.mkdir(parents=True, exist_ok=True)
    download(p["zone_url"], ZONE_FILE)
    for m in p["months"]:
        dest = raw_trip_file(p["year"], m)
        download(f"{p['base_url']}/{dest.name}", dest)
    print("ingest done")


if __name__ == "__main__":
    sys.exit(main())
