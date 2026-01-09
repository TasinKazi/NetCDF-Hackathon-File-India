#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python3

import os, re, csv
from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin, urlparse, urlunparse, urlencode, parse_qsl

import numpy as np
import h5py
import requests



TOKEN = "PUT_YOUR_EARTHDATA_TOKEN_HERE"   # <-- Earthdata token

LINK_LIST = "subset_links.txt"           # <-- file containing IMERG subset links (one per line)
OUT_DIR = "tmp_imerg"                    # <-- where files download
SAVE_BOXES_CSV = "imerg_3x3_boxes.csv"   # <-- output CSV

# Stations: (station_id, lat, lon)
SITES = [
    ("GEV", 19.657, 72.971),
    ("KIIT", 20.353, 85.817),
    ("DY_Patil_Uni", 18.646, 73.759),
    ("SNDT_Juhu", 19.09, 72.83),
    ("PCCOE", 18.65, 73.76),
    ("Raj_Bhavan", 18.94, 72.79),
    ("Sri_Sri_Uni", 20.4533, 85.7974),
    ("XIM", 20.1724, 85.7777),
    ("Bakul_Found", 20.2789, 85.8407),
    ("ITER_SOA", 20.2592, 85.7919),
]

MAX_FILES = 0           # 0 = process all links; otherwise limit count
DELETE_AFTER = True     # delete each file after extracting (saves disk)

PRIMARY_HOST = "data.gesdisc.earthdata.nasa.gov"
MIRROR_HOST  = "gpm1.gesdisc.eosdis.nasa.gov"

# Sue's requested headers format:
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "User-Agent": "imerg-stream-processor/1.0 (email for earth data)",
}


# -------------------------
# DOWNLOAD HELPERS
# -------------------------

def filename_from_url(url: str) -> str:
    m = re.search(r"[?&]LABEL=([^&]+)", url)
    return os.path.basename(m.group(1) if m else url.split("?")[0].rstrip("/").split("/")[-1])

def add_query_param(url: str, key: str, value: str) -> str:
    parts = list(urlparse(url))
    q = dict(parse_qsl(parts[4], keep_blank_values=True))
    q[key] = value
    parts[4] = urlencode(q)
    return urlunparse(parts)

def swap_host(url: str, new_host: str) -> str:
    parts = list(urlparse(url))
    parts[1] = new_host
    return urlunparse(parts)

def get_follow(session: requests.Session, url: str, *, max_hops=10, timeout=60):
    """Manual redirect follow (keeps headers stable)."""
    chain = [url]
    current = url
    for _ in range(max_hops):
        r = session.get(current, headers=session.headers, stream=True, timeout=timeout, allow_redirects=False)
        if 300 <= r.status_code < 400:
            loc = r.headers.get("Location")
            if not loc:
                return r, chain
            if not loc.lower().startswith("http"):
                loc = urljoin(current, loc)
            r.close()
            current = loc
            chain.append(current)
            continue
        return r, chain
    raise RuntimeError(f"Too many redirects for {url}")

def download_one(url: str, outdir: Path) -> Path:
    """
    Tries 4 ways (primary+mirror, header token vs ?token= query) because different endpoints behave differently.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    fname = filename_from_url(url)
    dest = outdir / fname

    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {fname}")
        return dest

    attempts = [
        ("header@primary", url),
        ("query@primary", add_query_param(url, "token", TOKEN)),
        ("header@mirror", swap_host(url, MIRROR_HOST)),
        ("query@mirror", add_query_param(swap_host(url, MIRROR_HOST), "token", TOKEN)),
    ]

    with requests.Session() as s:
        s.headers.update(HEADERS)

        for label, candidate in attempts:
            r, _ = get_follow(s, candidate)
            try:
                r.raise_for_status()
            except requests.HTTPError:
                if r.status_code in (401, 403):
                    print(f"{fname} [{label}] auth {r.status_code}")
                else:
                    print(f"{fname} [{label}] {r.status_code}")
                r.close()
                continue

            tmp = dest.with_suffix(".part")
            total = int(r.headers.get("Content-Length", 0))
            written = 0

            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1024 * 256):
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)

            r.close()

            if total and written != total:
                tmp.unlink(missing_ok=True)
                print(f"{fname} [{label}] incomplete ({written}/{total})")
                continue

            tmp.rename(dest)
            print(f"downloaded {fname} [{label}]")
            return dest

    raise RuntimeError(f"Failed to download: {url}")


# -------------------------
# IMERG PARSING
# -------------------------

def parse_time_from_name(name: str) -> datetime:
    # Example pattern: .20250101-S000000-E...
    m = re.search(r"\.(\d{8})-S(\d{6})-E", name)
    if not m:
        raise ValueError(f"cannot parse time from {name}")
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")

def normalize_grid(p, lat, lon):
    """
    Ensures:
      - p.shape == (len(lat), len(lon))
      - lat ascending (south->north)
      - lon ascending (west->east)
    """
    p = np.squeeze(np.asarray(p))
    lat = np.squeeze(np.asarray(lat))
    lon = np.squeeze(np.asarray(lon))

    if p.shape == (len(lat), len(lon)):
        pass
    elif p.shape == (len(lon), len(lat)):
        p = p.T
    else:
        raise ValueError(f"shape mismatch: p{p.shape}, lat{len(lat)}, lon{len(lon)}")

    if lat[0] > lat[-1]:
        lat = lat[::-1]
        p = p[::-1, :]

    if len(lon) > 1 and not np.all(np.diff(lon) > 0):
        order = np.argsort(lon)
        lon = lon[order]
        p = p[:, order]

    return p, lat, lon

def read_imerg_fields(path: Path):
    """
    Reads:
      - precipitation or precipitationCal
      - lat, lon
    Converts fill values to NaN and normalizes orientation.
    """
    with h5py.File(path, "r") as f:
        g = f["Grid"]

        if "precipitation" in g:
            var = "precipitation"
        elif "precipitationCal" in g:
            var = "precipitationCal"
        else:
            raise KeyError("no precip var found in /Grid (expected precipitation or precipitationCal)")

        p = np.squeeze(g[var][:]).astype("float32")
        lat = g["lat"][:]
        lon = g["lon"][:]

        fv = g[var].attrs.get("_FillValue")
        if fv is not None:
            p = np.where(p == fv, np.nan, p)

    p, latN, lonN = normalize_grid(p, lat, lon)
    return p, latN, lonN




def box_means_3x3_1deg(p, lat, lon, y, x):
    """
    Computes mean rain in 9 separate 1°x1° boxes arranged in a 3x3 block centered on (y,x).

    Lat bands:
      r1 (south):  [y-1.5, y-0.5)
      r2 (middle): [y-0.5, y+0.5)
      r3 (north):  [y+0.5, y+1.5)

    Lon bands:
      c1 (west):   [x-1.5, x-0.5)
      c2 (middle): [x-0.5, x+0.5)
      c3 (east):   [x+0.5, x+1.5)

    Returns dict keys: box_r1c1 ... box_r3c3 plus mean_3x3.
    """
    lat_edges = [y - 1.5, y - 0.5, y + 0.5, y + 1.5]
    lon_edges = [x - 1.5, x - 0.5, x + 0.5, x + 1.5]

    out = {}
    vals = []

    for r in range(3):
        for c in range(3):
            lat0, lat1 = lat_edges[r], lat_edges[r + 1]
            lon0, lon1 = lon_edges[c], lon_edges[c + 1]

            lat_mask = (lat >= lat0) & (lat < lat1)
            lon_mask = (lon >= lon0) & (lon < lon1)

            sub = p[np.ix_(lat_mask, lon_mask)]
            m = float(np.nanmean(sub)) if sub.size else np.nan

            key = f"box_r{r+1}c{c+1}"
            out[key] = m
            if not np.isnan(m):
                vals.append(m)

    out["mean_3x3"] = float(np.mean(vals)) if vals else np.nan
    return out


def main():
    outdir = Path(OUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    with open(LINK_LIST, "r") as f:
        links = [ln.strip() for ln in f if ln.strip().startswith("http")]

    # skip pdf/readme
    links = [u for u in links if not (u.lower().endswith(".pdf") or "readme" in u.lower())]

    if MAX_FILES > 0:
        links = links[:MAX_FILES]

    boxes_header = [
        "time_utc",
        "station_id", "site_lat", "site_lon",
        "source_file",
        "box_r1c1", "box_r1c2", "box_r1c3",
        "box_r2c1", "box_r2c2", "box_r2c3",
        "box_r3c1", "box_r3c2", "box_r3c3",
        "mean_3x3",
    ]

    if not os.path.exists(SAVE_BOXES_CSV):
        with open(SAVE_BOXES_CSV, "w", newline="") as f:
            csv.writer(f).writerow(boxes_header)

    ok = fail = rows_appended = 0

    for url in links:
        local = None
        try:
            local = download_one(url, outdir)
            when = parse_time_from_name(local.name)
            p, lat, lon = read_imerg_fields(local)

            rows = []
            for sid, la, lo in SITES:
                y = float(la)
                x = float(lo)
                bm = box_means_3x3_1deg(p, lat, lon, y, x)

                rows.append([
                    when.isoformat(),
                    sid, y, x,
                    local.name,
                    bm["box_r1c1"], bm["box_r1c2"], bm["box_r1c3"],
                    bm["box_r2c1"], bm["box_r2c2"], bm["box_r2c3"],
                    bm["box_r3c1"], bm["box_r3c2"], bm["box_r3c3"],
                    bm["mean_3x3"],
                ])

            with open(SAVE_BOXES_CSV, "a", newline="") as f:
                csv.writer(f).writerows(rows)

            rows_appended += len(rows)
            ok += 1
            print(f"appended {len(rows)} rows from {local.name}")

        except Exception as e:
            print("skip:", (local.name if local else "no_file"), "-", e)
            fail += 1

        finally:
            if DELETE_AFTER and local and local.exists():
                try:
                    local.unlink()
                except Exception:
                    pass

    print(f"\nDone. files ok={ok}, fail={fail}, rows_appended={rows_appended}")
    print("Output CSV:", os.path.abspath(SAVE_BOXES_CSV))


if __name__ == "__main__":
    main()

