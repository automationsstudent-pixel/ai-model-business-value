"""Fetch the raw data for the AI Model Business Value project.

Run this script once, on a computer with internet access, from the
project root:

    .\\.venv\\Scripts\\python.exe scripts\\fetch_data.py

It saves dated snapshots to ``data/raw/``:

* LMArena leaderboard history (Hugging Face dataset
  ``lmarena-ai/leaderboard-dataset``): subsets ``text_style_control``,
  ``text`` and ``webdev``, split ``full``.
* Artificial Analysis model list (free API endpoint
  ``/api/v2/language/models/free``): raw JSON plus a flattened CSV.
* ``arena_text_style_control_extract_<date>.csv``: only the categories the
  analysis uses. This is the file the notebook reads and the repo ships.
* ``fetch_log.json``: when the data was fetched, from where, and how many
  rows each file has.

To rebuild only the extract from files already downloaded:

    .\\.venv\\Scripts\\python.exe scripts\\fetch_data.py --extract-only

The notebook only reads these local files, so it never needs internet
access or the API key.

Data attribution: Artificial Analysis (https://artificialanalysis.ai/)
and LMArena (https://lmarena.ai/).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

# --- Paths --------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ENV_FILE = PROJECT_ROOT / ".env"

# --- Sources ------------------------------------------------------------
ARENA_DATASET = "lmarena-ai/leaderboard-dataset"
ARENA_SPLIT = "full"
# Subsets the analysis cannot run without.
ARENA_REQUIRED_SUBSETS = ["text_style_control", "text"]
# Nice-to-have subsets: a failure here is reported but does not stop the run.
ARENA_OPTIONAL_SUBSETS = ["webdev"]

# Categories the analysis uses; the extract keeps only these (well under
# GitHub's 100 MB file limit, instead of 180 MB for the full file).
EXTRACT_SUBSET = "text_style_control"
EXTRACT_CATEGORIES = [
    "overall",
    "coding",
    "industry_business_and_management_and_financial_operations",
    "industry_medicine_and_healthcare",
    "industry_software_and_it_services",
    "non_english",
]

AA_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
AA_KEY_NAME = "AA_API_KEY"
AA_MAX_PAGES = 20          # safety stop for the pagination loop
REQUEST_TIMEOUT_S = 60


class FetchError(RuntimeError):
    """Raised when a source cannot be fetched; the message says why."""


def snapshot_stamp() -> str:
    """Return today's date as YYYYMMDD, used in every output filename."""
    return datetime.now().strftime("%Y%m%d")


def load_api_key() -> str:
    """Read the Artificial Analysis key from the project's .env file.

    The key value is never printed or logged.
    """
    load_dotenv(ENV_FILE)
    key = (os.getenv(AA_KEY_NAME) or "").strip()
    if not key or key == "your_key_here":
        raise FetchError(
            f"{AA_KEY_NAME} is missing. Create {ENV_FILE.name} in the "
            f"project root with one line: {AA_KEY_NAME}=<your key>"
        )
    return key


# --- LMArena ------------------------------------------------------------
def fetch_arena_subset(subset: str) -> pd.DataFrame:
    """Download one LMArena subset (full history) as a DataFrame."""
    # Imported here so the AA-only path works even if `datasets` is absent.
    from datasets import load_dataset

    try:
        ds = load_dataset(ARENA_DATASET, subset, split=ARENA_SPLIT)
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise FetchError(
            f"Could not download LMArena subset '{subset}': {exc}"
        ) from exc
    return ds.to_pandas()


# --- Artificial Analysis ------------------------------------------------
def fetch_aa_models(api_key: str) -> dict[str, Any]:
    """Download every page of the AA free model list.

    Returns the first page's envelope (tier, index version) with
    ``data`` replaced by the models from all pages.
    """
    headers = {"x-api-key": api_key, "Accept": "application/json"}
    all_models: list[dict[str, Any]] = []
    envelope: dict[str, Any] = {}

    for page in range(1, AA_MAX_PAGES + 1):
        try:
            resp = requests.get(
                AA_URL,
                headers=headers,
                params={"page": page},
                timeout=REQUEST_TIMEOUT_S,
            )
        except requests.RequestException as exc:
            raise FetchError(f"Network error calling {AA_URL}: {exc}") from exc

        if resp.status_code in (401, 403):
            raise FetchError(
                f"Artificial Analysis rejected the API key "
                f"(HTTP {resp.status_code}). Check {AA_KEY_NAME} in .env."
            )
        if resp.status_code == 429:
            raise FetchError(
                "Artificial Analysis rate limit reached (free tier: 100 "
                "requests per 24 hours). Try again later."
            )
        if not resp.ok:
            raise FetchError(
                f"Artificial Analysis returned HTTP {resp.status_code}: "
                f"{resp.text[:300]}"
            )

        body = resp.json()
        if not envelope:
            envelope = {k: v for k, v in body.items() if k != "data"}
        all_models.extend(body.get("data", []))

        pagination = body.get("pagination") or {}
        if not pagination.get("has_more"):
            break
    else:
        raise FetchError(
            f"Stopped after {AA_MAX_PAGES} pages; pagination never ended."
        )

    if not all_models:
        raise FetchError("Artificial Analysis returned no models.")

    envelope["data"] = all_models
    return envelope


def flatten_aa_models(models: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten nested model objects into one row per model.

    Nested keys are joined with a double underscore, e.g.
    ``pricing__price_1m_input_tokens``.
    """
    return pd.json_normalize(models, sep="__")


# --- Saving -------------------------------------------------------------
def save_csv(df: pd.DataFrame, name: str, stamp: str) -> dict[str, Any]:
    """Write a DataFrame to data/raw/<name>_<stamp>.csv and describe it."""
    path = RAW_DIR / f"{name}_{stamp}.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"  saved {path.relative_to(PROJECT_ROOT)}  "
          f"({len(df):,} rows x {df.shape[1]} columns)")
    return {"file": path.name, "rows": len(df), "columns": df.shape[1]}


def make_arena_extract(stamp: str) -> dict[str, Any]:
    """Save the analysis categories of the style-controlled subset.

    Reads ``arena_text_style_control_full_<stamp>.csv`` and writes
    ``arena_text_style_control_extract_<stamp>.csv`` next to it.
    """
    source = RAW_DIR / f"arena_{EXTRACT_SUBSET}_{ARENA_SPLIT}_{stamp}.csv"
    if not source.exists():
        raise FetchError(f"Cannot build the extract: {source.name} not found.")
    df = pd.read_csv(source)
    extract = df[df["category"].isin(EXTRACT_CATEGORIES)]
    entry = save_csv(extract, f"arena_{EXTRACT_SUBSET}_extract", stamp)
    entry["categories"] = EXTRACT_CATEGORIES
    return entry


def latest_snapshot_stamp() -> str:
    """Return the newest snapshot date found in data/raw/."""
    stamps = sorted(
        p.stem.rsplit("_", 1)[-1]
        for p in RAW_DIR.glob(f"arena_{EXTRACT_SUBSET}_{ARENA_SPLIT}_*.csv")
    )
    if not stamps:
        raise FetchError("No downloaded LMArena file found in data/raw/.")
    return stamps[-1]


def main() -> int:
    """Fetch every source, save the snapshots and write fetch_log.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-arena", action="store_true",
                        help="do not download LMArena data")
    parser.add_argument("--skip-aa", action="store_true",
                        help="do not call the Artificial Analysis API")
    parser.add_argument("--extract-only", action="store_true",
                        help="only rebuild the LMArena extract from the "
                             "latest downloaded file")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.extract_only:
        try:
            stamp = latest_snapshot_stamp()
            print(f"LMArena: building extract from snapshot {stamp} ...")
            make_arena_extract(stamp)
        except FetchError as exc:
            print(f"\nERROR: {exc}", file=sys.stderr)
            return 1
        return 0

    stamp = snapshot_stamp()
    log: dict[str, Any] = {
        "snapshot_date": stamp,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "files": [],
        "warnings": [],
        "sources": {
            "lmarena": f"https://huggingface.co/datasets/{ARENA_DATASET}",
            "artificial_analysis": AA_URL,
        },
        "attribution": "Artificial Analysis (artificialanalysis.ai); "
                       "LMArena (lmarena.ai)",
    }

    try:
        if not args.skip_aa:
            print("Artificial Analysis: fetching model list ...")
            payload = fetch_aa_models(load_api_key())
            json_path = RAW_DIR / f"aa_models_free_{stamp}.json"
            json_path.write_text(json.dumps(payload, indent=2),
                                 encoding="utf-8")
            print(f"  saved {json_path.relative_to(PROJECT_ROOT)}")
            entry = save_csv(flatten_aa_models(payload["data"]),
                             "aa_models_free", stamp)
            entry["tier"] = payload.get("tier")
            entry["intelligence_index_version"] = payload.get(
                "intelligence_index_version")
            log["files"].append(entry)

        if not args.skip_arena:
            for subset in ARENA_REQUIRED_SUBSETS + ARENA_OPTIONAL_SUBSETS:
                print(f"LMArena: downloading '{subset}' ({ARENA_SPLIT}) ...")
                try:
                    df = fetch_arena_subset(subset)
                except FetchError as exc:
                    if subset in ARENA_OPTIONAL_SUBSETS:
                        print(f"  WARNING (optional, skipped): {exc}")
                        log["warnings"].append(str(exc))
                        continue
                    raise
                log["files"].append(
                    save_csv(df, f"arena_{subset}_{ARENA_SPLIT}", stamp))

            print("LMArena: building the analysis extract ...")
            log["files"].append(make_arena_extract(stamp))

    except FetchError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    log_path = RAW_DIR / "fetch_log.json"
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"\nDone. Log written to {log_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
