"""Create one temporary species cache from the verified crops and provider polygons."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

from design import E6_SCRIPT, load_index, load_plan, sha, write

sys.path.insert(0, str(E6_SCRIPT.parent))
from prepare_samples import GRAY, mask_leaf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("code")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    index = load_index(args.code, load_plan())
    sources = defaultdict(list)
    for row in index.values():
        sources[row["source_id"]].append(row)
    records = {}
    for count, batch in enumerate(sources.values(), 1):
        source = batch[0]
        assert sha(source["local_label_path"]) == source["label_sha256"], source["source_id"]
        for crop in batch:
            image, area = mask_leaf(crop, source)
            path = args.output / f'{crop["crop_id"]}.png'
            image.save(path, compress_level=1)
            records[crop["crop_id"]] = {"crop_path": str(path.resolve()), "crop_png_sha256": sha(path),
                                         "leaf_fraction": area}
        if count % 500 == 0 or count == len(sources):
            print(f"Mask {args.code}: {count}/{len(sources)} photos and {len(records)} crops", flush=True)
    assert records.keys() == index.keys()
    write(args.output / "masks.json", {"crops": records, "fill_rgb": GRAY})


if __name__ == "__main__":
    main()
