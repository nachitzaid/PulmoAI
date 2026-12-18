"""Download NIH ChestX-ray14 images from the public NIH mirror.

The metadata CSV must already exist at data/NIH/Data_Entry_2017.csv.
Downloads are resumable: existing files are skipped.
"""
import argparse
import csv
import os
import random
import time
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import urlopen

BASE = "https://nih-chest-x-rays.s3.us-east-2.amazonaws.com/images_1024x1024/"


def download_one(name, out_dir):
    target = os.path.join(out_dir, name)
    if os.path.exists(target) and os.path.getsize(target) > 0:
        try:
            with Image.open(target) as image:
                image.verify()
            return "skipped"
        except (OSError, SyntaxError, ValueError):
            pass
    tmp = target + ".part"
    last_error = None
    for attempt in range(4):
        try:
            with urlopen(BASE + name, timeout=120) as src, open(tmp, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            with Image.open(tmp) as image:
                image.verify()
            os.replace(tmp, target)
            return "downloaded"
        except Exception as exc:
            last_error = exc
            if os.path.exists(tmp):
                os.remove(tmp)
            time.sleep(2 + attempt * 3)
    return f"error: {last_error}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="0 means all images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = os.path.join("data", "NIH")
    csv_path = os.path.join(root, "Data_Entry_2017.csv")
    out_dir = os.path.join(root, "images")
    os.makedirs(out_dir, exist_ok=True)
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        names = [row["Image Index"] for row in csv.DictReader(f)]
    if args.limit:
        random.Random(args.seed).shuffle(names)
        names = names[:args.limit]
    print(f"Images à récupérer : {len(names)}")
    done = errors = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(download_one, name, out_dir) for name in names]
        for future in as_completed(futures):
            result = future.result()
            if result.startswith("error"):
                errors += 1
                print(result)
            else:
                done += 1
            if (done + errors) % 100 == 0:
                print(f"Progression : {done + errors}/{len(names)} | erreurs : {errors}")
    print(f"Terminé. téléchargées/ignorées : {done}, erreurs : {errors}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
