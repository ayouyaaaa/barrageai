"""Recherche des datasets 'barrage' sur Data.gov.ma (API CKAN) et téléchargement des ressources.

Usage :
    python src/ingestion/fetch_ckan.py search            # liste les datasets trouvés
    python src/ingestion/fetch_ckan.py download <id>
        # télécharge les ressources CSV/XLS d'un dataset
"""
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
BASE = os.getenv("CKAN_BASE_URL", "https://data.gov.ma/data/fr/api/3/action")
RAW = Path("data/raw")
KEYWORDS = ["barrage", "barrages", "retenue", "ressources en eau"]


def api(action: str, **params):
    r = requests.get(f"{BASE}/{action}", params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    if not data.get("success"):
        raise RuntimeError(f"Erreur CKAN : {data}")
    return data["result"]


def search():
    seen = {}
    for kw in KEYWORDS:
        for ds in api("package_search", q=kw, rows=50)["results"]:
            seen[ds["id"]] = ds
    for ds in seen.values():
        formats = {r.get("format", "?") for r in ds.get("resources", [])}
        print(f"{ds['id']} | {ds['title']} | formats : {', '.join(sorted(formats))}")
    print(f"\n{len(seen)} dataset(s) trouvé(s).")


def download(dataset_id: str):
    ds = api("package_show", id=dataset_id)
    RAW.mkdir(parents=True, exist_ok=True)
    for res in ds.get("resources", []):
        fmt = (res.get("format") or "").lower()
        if fmt not in {"csv", "xls", "xlsx", "json"}:
            continue
        out = RAW / f"{dataset_id}_{res['id']}.{fmt}"
        content = requests.get(res["url"], timeout=60).content
        out.write_bytes(content)
        print(f"OK {out} ({len(content)} octets)")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "search":
        search()
    elif len(sys.argv) == 3 and sys.argv[1] == "download":
        download(sys.argv[2])
    else:
        print(__doc__)
