import requests, csv, time
from pathlib import Path
from PIL import Image
from io import BytesIO

BASE = Path("dataset/identity_external_test")
session = requests.Session()
session.headers.update({"User-Agent": "FoodShieldAIResearch/1.0"})

queries = {
    "wheat_flour": ["wheat flour", "atta flour", "whole wheat flour"],
    "rice_flour": ["rice flour", "rice powder", "rice flour food"],
    "other": ["cocoa powder", "coffee powder", "black pepper powder", "paprika powder"]
}

records = []
for folder, terms in queries.items():
    out = BASE / folder
    out.mkdir(parents=True, exist_ok=True)
    existing = len(list(out.glob("*.jpg")))
    count = existing
    print(f"\n{folder}: already have {existing}")

    for term in terms:
        if count >= 10:
            break
        try:
            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": term,
                "gsrnamespace": 6,
                "gsrlimit": 50,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
                "iiurlwidth": 640,
                "format": "json"
            }
            data = session.get(
                "https://commons.wikimedia.org/w/api.php",
                params=params, timeout=30
            ).json()

            for page in data.get("query", {}).get("pages", {}).values():
                if count >= 10:
                    break
                info = page.get("imageinfo", [{}])[0]
                url = info.get("thumburl") or info.get("url")
                if not url:
                    continue
                try:
                    response = session.get(url, timeout=25)
                    response.raise_for_status()
                    img = Image.open(BytesIO(response.content)).convert("RGB")
                    if min(img.size) < 150:
                        continue

                    filename = f"commons_{count+1:02d}.jpg"
                    img.save(out / filename, "JPEG", quality=90)
                    meta = info.get("extmetadata", {})
                    records.append({
                        "category": folder,
                        "filename": filename,
                        "query": term,
                        "title": page.get("title", ""),
                        "source_url": info.get("descriptionurl", ""),
                        "license": meta.get("LicenseShortName", {}).get("value", "")
                    })
                    count += 1
                    print(" Saved", filename, "-", term)
                    time.sleep(0.3)
                except Exception:
                    continue
        except Exception as e:
            print("Search error:", term, str(e)[:100])

    print("Final count:", count, "/10")

with (BASE / "retry_sources.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "category", "filename", "query", "title", "source_url", "license"
    ])
    writer.writeheader()
    writer.writerows(records)

print("\nRETRY COMPLETE")
