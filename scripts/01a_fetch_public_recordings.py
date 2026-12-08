"""PROOF OF CONCEPT: automatically fetch openly available folk recordings for each tradition.

Sources (both have public APIs and record each file's licence):
  - Internet Archive (archive.org), audio items matching the tradition's name
  - Wikimedia Commons, audio files matching the tradition's name

Files go to <real_raw>/<form_id>/ and rows are added to <real_meta>, with:
  singer_id = the creator/artist named by the source, else the item id (one item = one 'singer')
  source    = the page URL
  consent   = 'public-archive: <licence>'
  notes     = 'AUTO-FETCHED, verify by ear: <title>'

WARNING: search results are noisy. A hit for "Baul" may be a lecture, a film song or a different
tradition. Listen to every file and delete the wrong ones before trusting any result.
This is good enough to prove the pipeline works on real audio; it is NOT the final dataset.

Usage: python scripts/01a_fetch_public_recordings.py --config config.poc.yaml [--only baul] [--dry-run]
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import requests

from ftf.config import cli, ensure, load_config

UA = "FlatteningTheFolk/0.1 (student research project; contact: your-email@example.com)"
IA_SEARCH = "https://archive.org/advancedsearch.php"
IA_META = "https://archive.org/metadata/{}"
IA_FILE = "https://archive.org/download/{}/{}"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
IA_AUDIO_FORMATS = ["VBR MP3", "MP3", "128Kbps MP3", "64Kbps MP3", "Ogg Vorbis", "Flac", "WAVE"]
COMMONS_EXT = {".ogg", ".oga", ".flac", ".wav", ".mp3"}
COLUMNS = ["file", "form_id", "singer_id", "source", "consent", "notes"]

session = requests.Session()
session.headers["User-Agent"] = UA


def get_json(url, params=None, pause=1.0):
    for attempt in range(3):
        try:
            r = session.get(url, params=params, timeout=30)
            r.raise_for_status()
            time.sleep(pause)            # be polite to free public services
            return r.json()
        except Exception as e:
            if attempt == 2:
                print(f"    request failed: {e}")
                return None
            time.sleep(3 * (attempt + 1))


def download(url, dest):
    if dest.exists():
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with session.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
        tmp.rename(dest)
        time.sleep(1.0)
        return True
    except Exception as e:
        print(f"    download failed: {e}")
        tmp.unlink(missing_ok=True)
        return False


def safe(text, n=60):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")[:n] or "x"


def strip_html(text):
    return re.sub(r"<[^>]+>", "", str(text or "")).strip()


def seconds(length):
    """archive.org 'length' is '245.3' or 'mm:ss' or 'hh:mm:ss'."""
    try:
        parts = [float(p) for p in str(length).split(":")]
    except ValueError:
        return None
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


# ---------------------------------------------------------------- Internet Archive

def ia_candidates(form, fc):
    name = form["name"]
    query = (f'(title:("{name}") OR subject:("{name}") OR description:("{name} folk")) '
             f'AND mediatype:(audio)')
    if fc["require_licence"]:
        query += " AND licenseurl:*"
    params = {"q": query, "fl[]": ["identifier", "title", "creator", "licenseurl"],
              "rows": fc["max_items_per_source"], "page": 1, "output": "json", "sort[]": "downloads desc"}
    data = get_json(IA_SEARCH, params)
    docs = (data or {}).get("response", {}).get("docs", [])
    out = []
    for doc in docs:
        meta = get_json(IA_META.format(doc["identifier"]))
        if not meta:
            continue
        files = meta.get("files", [])
        picked = []
        for fmt in IA_AUDIO_FORMATS:                      # first audio format the item has
            picked = [f for f in files if f.get("format") == fmt]
            if picked:
                break
        creator = doc.get("creator")
        creator = creator[0] if isinstance(creator, list) and creator else creator
        n = 0
        for f in picked:
            dur = seconds(f.get("length", ""))
            if dur is not None and not (fc["min_seconds"] <= dur <= fc["max_seconds"]):
                continue
            out.append({
                "url": IA_FILE.format(doc["identifier"], requests.utils.quote(f["name"])),
                "ext": Path(f["name"]).suffix.lower() or ".mp3",
                "item": f"ia_{doc['identifier']}", "file_key": f["name"],
                "creator": strip_html(creator), "title": strip_html(doc.get("title", "")),
                "licence": doc.get("licenseurl") or "no licence stated",
                "page": f"https://archive.org/details/{doc['identifier']}",
            })
            n += 1
            if n >= fc["max_files_per_item"]:
                break
    return out


# ---------------------------------------------------------------- Wikimedia Commons

def commons_candidates(form, fc):
    params = {"action": "query", "format": "json", "generator": "search",
              "gsrsearch": f'"{form["name"]}" filetype:audio', "gsrnamespace": 6,
              "gsrlimit": fc["max_items_per_source"], "prop": "imageinfo",
              "iiprop": "url|mime|extmetadata"}
    data = get_json(COMMONS_API, params)
    pages = (data or {}).get("query", {}).get("pages", {})
    out = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        url = info.get("url", "")
        ext = Path(url).suffix.lower()
        if ext not in COMMONS_EXT or not info.get("mime", "").startswith(("audio", "application/ogg")):
            continue
        em = info.get("extmetadata", {})
        out.append({
            "url": url, "ext": ext, "item": f"commons_{safe(page['title'], 80)}", "file_key": page["title"],
            "creator": strip_html(em.get("Artist", {}).get("value", "")),
            "title": page["title"].replace("File:", ""),
            "licence": em.get("LicenseShortName", {}).get("value", "no licence stated"),
            "page": info.get("descriptionurl", url),
        })
    return out


# ---------------------------------------------------------------- main

def main():
    parser = cli(__doc__)
    parser.add_argument("--only", help="fetch just this form_id")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched, download nothing")
    args = parser.parse_args()
    cfg = load_config(args.config)
    fc = cfg.get("fetch", {})
    fc = {"max_items_per_source": 25, "max_files_per_item": 2, "max_files_per_form": 20,
          "min_seconds": 30, "max_seconds": 900, "require_licence": False,
          "sources": ["internet_archive", "wikimedia_commons"], **fc}
    raw = ensure(cfg["paths"]["real_raw"])
    meta_path = Path(cfg["paths"]["real_meta"])
    meta = pd.read_csv(meta_path, dtype=str).fillna("") if meta_path.exists() else pd.DataFrame(columns=COLUMNS)
    have = set(meta["file"])
    log_rows = []

    for form in cfg["forms"]:
        if args.only and form["id"] != args.only:
            continue
        print(f"\n== {form['name']} ({form['region']})")
        cands = []
        if "internet_archive" in fc["sources"]:
            cands += ia_candidates(form, fc)
        if "wikimedia_commons" in fc["sources"]:
            cands += commons_candidates(form, fc)
        print(f"   {len(cands)} candidate files")
        folder = ensure(raw / form["id"])
        got = 0
        for c in cands:
            if got >= fc["max_files_per_form"]:
                break
            name = f"{safe(c['item'], 70)}__{safe(Path(c['file_key']).stem, 40)}{c['ext']}"
            rel = f"{form['id']}/{name}"
            log_rows.append({"form_id": form["id"], "file": rel, **c})
            if args.dry_run:
                print(f"   would fetch: {c['title'][:70]}  [{c['licence']}]")
                got += 1
                continue
            if rel in have or download(c["url"], folder / name):
                if rel not in have:
                    singer = safe(c["creator"], 50) if c["creator"] else c["item"]
                    meta = pd.concat([meta, pd.DataFrame([{
                        "file": rel, "form_id": form["id"], "singer_id": singer, "source": c["page"],
                        "consent": f"public-archive: {c['licence']}",
                        "notes": f"AUTO-FETCHED, verify by ear: {c['title'][:120]}"}])], ignore_index=True)
                    have.add(rel)
                    meta[COLUMNS].to_csv(meta_path, index=False)      # save as we go
                got += 1
        print(f"   {got} files {'listed' if args.dry_run else 'in folder'}")

    pd.DataFrame(log_rows).to_csv(Path(cfg["paths"]["real_raw"]).parent / "fetch_log.csv", index=False)
    if not args.dry_run:
        counts = meta.groupby("form_id").agg(files=("file", "count"), singers=("singer_id", "nunique"))
        print("\n" + counts.to_string())
        print("\nNEXT: listen to every file, delete the ones that aren't the tradition, then run "
              "01_prepare_real.py with the same --config.")


if __name__ == "__main__":
    main()
