"""Multi-source lyrics scraper for 75 missing songs."""
import csv, json, re, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

enriched = list(csv.DictReader(open("tasks/misongyny/data/test_with_lyrics.csv")))
missing = [r for r in enriched if not r.get("lyrics","").strip()]
print(f"Missing: {len(missing)}")

# Also check train missing
import pandas as pd
big = pd.read_csv("tasks/misongyny/data/train_pahse_misongyny_26.csv")
train_missing = big[big["lyrics"].isna() | (big["lyrics"] == "")].shape[0]
print(f"Train missing lyrics: {train_missing}/{len(big)}")

def clean(s):
    return re.sub(r'[^\w\s]', '', s.lower()).strip()

def try_lyrics_ovh(title, artist):
    """lyrics.ovh API"""
    for a in [artist.split("(Ft.")[0].strip(), artist.split("(ft.")[0].strip(), artist]:
        for t in [title.split("(")[0].strip(), title]:
            try:
                url = f"https://api.lyrics.ovh/v1/{urllib.parse.quote(a)}/{urllib.parse.quote(t)}"
                req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
                resp = urllib.request.urlopen(req, timeout=8)
                data = json.loads(resp.read())
                if data.get("lyrics","").strip() and len(data["lyrics"]) > 50:
                    return data["lyrics"]
            except: pass
    return ""

def try_letras_com(title, artist):
    """Scrape letras.com"""
    artist_slug = re.sub(r'[^a-z0-9]', '-', artist.lower().split("(")[0].strip())
    title_slug = re.sub(r'[^a-z0-9]', '-', title.lower().split("(")[0].strip())
    artist_slug = re.sub(r'-+', '-', artist_slug).strip('-')
    title_slug = re.sub(r'-+', '-', title_slug).strip('-')
    url = f"https://www.letras.com/{artist_slug}/{title_slug}/"
    try:
        req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
        resp = urllib.request.urlopen(req, timeout=8)
        html = resp.read().decode("utf-8", errors="ignore")
        # Extract lyrics from div.lyric-original or similar
        m = re.search(r'<div class="lyric-original">(.*?)</div>', html, re.DOTALL)
        if not m:
            m = re.search(r'<div class="cnt-letra[^"]*">(.*?)</div>', html, re.DOTALL)
        if m:
            text = re.sub(r'<br\s*/?>', '\n', m.group(1))
            text = re.sub(r'<[^>]+>', '', text).strip()
            if len(text) > 50: return text
    except: pass
    return ""

def try_genius_scrape(title, artist):
    """Scrape Genius search results page"""
    query = urllib.parse.quote(f"{title} {artist.split('(')[0].strip()}")
    try:
        url = f"https://genius.com/api/search/multi?q={query}"
        req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=8)
        data = json.loads(resp.read())
        hits = data.get("response",{}).get("sections",[])
        for section in hits:
            for hit in section.get("hits",[]):
                song_url = hit.get("result",{}).get("url","")
                if song_url:
                    req2 = urllib.request.Request(song_url, headers={"User-Agent":"Mozilla/5.0"})
                    resp2 = urllib.request.urlopen(req2, timeout=10)
                    html = resp2.read().decode("utf-8", errors="ignore")
                    # Extract from data-lyrics-container
                    parts = re.findall(r'data-lyrics-container="true"[^>]*>(.*?)</div>', html, re.DOTALL)
                    if parts:
                        text = "\n".join(parts)
                        text = re.sub(r'<br\s*/?>', '\n', text)
                        text = re.sub(r'<[^>]+>', '', text).strip()
                        if len(text) > 50: return text
                    break
            if song_url: break
    except: pass
    return ""

def fetch_all(r):
    title, artist = r["song_title"], r["song_artist"]
    # Try sources in order
    for fn, name in [(try_lyrics_ovh, "ovh"), (try_letras_com, "letras"), (try_genius_scrape, "genius")]:
        lyrics = fn(title, artist)
        if lyrics:
            return r["id"], lyrics, name
    return r["id"], "", "none"

print("Scraping from 3 sources (lyrics.ovh, letras.com, genius)...")
results = {}
sources = {}
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = {ex.submit(fetch_all, r): r["id"] for r in missing}
    for i, f in enumerate(as_completed(futs)):
        rid, lyrics, source = f.result()
        results[rid] = lyrics
        sources[rid] = source
        if (i+1) % 10 == 0:
            found = sum(1 for v in results.values() if v)
            print(f"  {i+1}/{len(missing)} (found {found})")

from collections import Counter
found = sum(1 for v in results.values() if v)
print(f"\nFound: {found}/{len(missing)}")
print(f"Sources: {Counter(sources.values())}")

# Update enriched
by_id = {r["id"]: r for r in enriched}
for rid, lyrics in results.items():
    if lyrics:
        by_id[rid]["lyrics"] = lyrics

with open("tasks/misongyny/data/test_with_lyrics.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=["id","song_title","song_artist","lyrics"])
    w.writeheader()
    for r in enriched:
        w.writerow(by_id.get(r["id"], r))

still_missing = sum(1 for r in enriched if not by_id.get(r["id"],r).get("lyrics","").strip())
print(f"Final: {len(enriched)-still_missing}/{len(enriched)} con lyrics ({still_missing} sin)")
print("Saved")
