import requests, csv, time
from pathlib import Path
from PIL import Image
from io import BytesIO

BASE = Path("dataset/identity_external_test")
BASE.mkdir(parents=True, exist_ok=True)

categories = {
    "turmeric": "turmeric powder",
    "wheat_flour": "wheat flour powder",
    "chilli_powder": "red chilli powder",
    "rice_flour": "rice flour powder",
    "other": "food powder spices and non food objects"
}

session = requests.Session()
session.headers.update({"User-Agent": "FoodShieldAI-Research/1.0 (image dataset research)"})
records = []

for folder, query in categories.items():
    out = BASE / folder
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    print(f"\nDownloading {folder}...")

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f'filetype:bitmap "{query}"',
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 640,
        "format": "json"
    }

    try:
        response = session.get(
            "https://commons.wikimedia.org/w/api.php",
            params=params, timeout=30
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})

        for page in pages.values():
            if count >= 10:
                break
            info = page.get("imageinfo", [{}])[0]
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue

            try:
                r = session.get(url, timeout=30)
                r.raise_for_status()
                img = Image.open(BytesIO(r.content)).convert("RGB")
                if img.width < 150 or img.height < 150:
                    continue

                filename = f"commons_{count+1:02d}.jpg"
                img.save(out / filename, "JPEG", quality=92)

                meta = info.get("extmetadata", {})
                records.append({
                    "category": folder,
                    "filename": filename,
                    "title": page.get("title", ""),
                    "source_url": info.get("descriptionurl", ""),
                    "license": meta.get("LicenseShortName", {}).get("value", ""),
                    "artist": meta.get("Artist", {}).get("value", "")
                })
                count += 1
                print(f"  Saved {filename}")
                time.sleep(0.3)
            except Exception as e:
                print("  Skipped image:", str(e)[:100])

    except Exception as e:
        print("  Category download error:", str(e)[:150])

    print(f"  Downloaded: {count}/10")

with (BASE / "download_sources.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=["category", "filename", "title", "source_url", "license", "artist"]
    )
    writer.writeheader()
    writer.writerows(records)

print("\nDOWNLOAD COMPLETE")
print("Total downloaded:", len(records))
print("Source records:", BASE / "download_sources.csv")
