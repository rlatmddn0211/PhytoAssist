"""Draw the fixed E6 sample and export label-blind leaf images."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
POST = HERE.parent
MANIFESTS = POST / "R1_Comment1_All15_Data_20261115" / "manifests"
SOURCE_MANIFEST = MANIFESTS / "prepared_sources.jsonl"
CROP_MANIFEST = MANIFESTS / "crops.jsonl"
TRIAL = POST / "All15_Experiments_20261115/02_environment_holdout/results/all_source_predictions.jsonl"
PRIVATE = HERE / "analysis_only"
IMAGES = HERE / "blinded_images"
OUTPUT = HERE / "outputs/20261124_E6"
SEED = 20261124
GRAY = (235, 237, 240)


def json_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def select_photographs(trial, rng):
    panels = defaultdict(list)
    for row in trial.values():
        panels[row["species_code"], row["label_index"], row["place"]].append(row)
    species = sorted({key[0] for key in panels})
    assert len(species) == 15 and len(panels) == 90
    rng.shuffle(species)
    selected = []
    for number, code in enumerate(species):
        for label in range(3):
            for place, offset in (("L", 1), ("B", 2)):
                amount = 3 + (label == (number + offset) % 3)
                by_date = defaultdict(list)
                for row in sorted(panels[code, label, place], key=lambda r: r["source_id"]):
                    by_date[row["date"]].append(row)
                dates = sorted(by_date)
                rng.shuffle(dates)
                chosen = [rng.choice(by_date[day]) for day in dates[:amount]]
                if len(chosen) < amount:
                    used = {row["source_id"] for row in chosen}
                    left = [row for day in sorted(by_date) for row in by_date[day] if row["source_id"] not in used]
                    chosen.extend(rng.sample(left, amount - len(chosen)))
                selected.extend(chosen)
    rng.shuffle(selected)
    assert len({row["source_id"] for row in selected}) == len(selected) == 300
    assert Counter(r["species_code"] for r in selected) == Counter({code: 20 for code in species})
    assert Counter(r["label_index"] for r in selected) == {0: 100, 1: 100, 2: 100}
    assert Counter(r["place"] for r in selected) == {"L": 150, "B": 150}
    assert all(count == 50 for count in Counter((r["label_index"], r["place"]) for r in selected).values())
    return selected


def mask_leaf(crop, source):
    label_path = Path(source["local_label_path"])
    annotation = json.loads(label_path.read_text(encoding="utf-8"))["annotations"][crop["annotation_index"]]
    assert annotation["plant_polygonTitle"] == crop["annotation_title"]
    polygon = np.asarray(annotation["plant_polygon"], dtype=float).reshape(-1, 2)
    x0, y0, x1, y1 = crop["box_xyxy"]
    assert len(polygon) >= 3 and x1 > x0 and y1 > y0
    scale = np.array([224 / (x1 - x0), 224 / (y1 - y0)])
    points = np.rint((polygon - [x0, y0]) * scale).astype(np.int32)
    mask = np.zeros((224, 224), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    keep = mask.astype(bool)
    assert keep.any()
    crop_path = Path(crop["crop_path"])
    assert digest(crop_path) == crop["crop_png_sha256"]
    with Image.open(crop_path) as original:
        rgb = np.asarray(original.convert("RGB"))
    assert rgb.shape == (224, 224, 3)
    blinded = np.full_like(rgb, GRAY)
    blinded[keep] = rgb[keep]
    return Image.fromarray(blinded), round(float(keep.mean()), 6)


def contact_sheets(records, directory):
    directory.mkdir(exist_ok=True)
    for offset in range(0, len(records), 60):
        card = Image.new("RGB", (1000, 780), "white")
        draw = ImageDraw.Draw(card)
        for i, row in enumerate(records[offset : offset + 60]):
            top, left = (i // 10) * 130, (i % 10) * 100
            with Image.open(IMAGES / f'{row["id"]}.png') as crop:
                thumbnail = crop.resize((92, 92), Image.Resampling.LANCZOS)
            card.paste(thumbnail, (left + 4, top + 18))
            draw.text((left + 6, top + 3), row["id"], fill="#18232d")
        card.save(directory / f"contact_{offset // 60 + 1}.png")


def main():
    for path in (PRIVATE, IMAGES, OUTPUT):
        path.mkdir(parents=True, exist_ok=True)
    predictions = list(json_lines(TRIAL))
    trial = {row["source_id"]: row for row in predictions}
    assert len(trial) == len(predictions) == 24705
    rng = Random(SEED)
    sample = select_photographs(trial, rng)
    source_ids = {row["source_id"] for row in sample}
    sources = {row["source_id"]: row for row in json_lines(SOURCE_MANIFEST) if row["source_id"] in source_ids}
    assert sources.keys() == source_ids
    crops = defaultdict(list)
    for row in json_lines(CROP_MANIFEST):
        if row["source_id"] in source_ids:
            crops[row["source_id"]].append(row)
    assert crops.keys() == source_ids
    public, key = [], []
    for i, photo in enumerate(sample, start=1):
        sid = photo["source_id"]
        choices = sorted(crops[sid], key=lambda r: r["crop_id"])
        assert len(choices) == photo["leaf_crops"]
        crop = rng.choice(choices)
        for field in ("species_code", "place", "group", "date", "label_index"):
            assert photo[field] == crop[field] == sources[sid][field]
        identifier = f"E6-{i:03}"
        leaf, fraction = mask_leaf(crop, sources[sid])
        filename = IMAGES / f"{identifier}.png"
        leaf.save(filename)
        public.append({"id": identifier, "species": photo["plant_name"]})
        key.append({
            "id": identifier, "source_id": sid, "crop_id": crop["crop_id"],
            "species": photo["plant_name"], "species_code": photo["species_code"],
            "treatment": photo["label"], "label_index": photo["label_index"], "place": photo["place"],
            "group": photo["group"], "date": photo["date"],
            "annotation_index": crop["annotation_index"], "crop_sha256": crop["crop_png_sha256"],
            "visible_leaf_fraction": fraction, "blinded_image_sha256": digest(filename),
        })
    assert len({row["blinded_image_sha256"] for row in key}) == len(key)
    save_json(PRIVATE / "sample_key.json", {
        "seed": SEED, "test_photographs": len(trial), "records": key,
        "inputs": {str(p.relative_to(POST)): digest(p) for p in (TRIAL, SOURCE_MANIFEST, CROP_MANIFEST)},
    })
    save_json(HERE / "blinded_index.json", public)
    with ZipFile(OUTPUT / "E6_Blinded_Images.zip", "w", compression=ZIP_STORED) as archive:
        for row in public:
            path = IMAGES / f'{row["id"]}.png'
            archive.write(path, arcname=f"images/{path.name}")
    contact_sheets(public, PRIVATE / "contact_preview")
    dates = len({r["date"] for r in key})
    coverage = [r["visible_leaf_fraction"] for r in key]
    print(f"300 unique photographs and crops from {dates} dates. Leaf pixel coverage {min(coverage):.1%}–{max(coverage):.1%}.")


if __name__ == "__main__":
    main()
