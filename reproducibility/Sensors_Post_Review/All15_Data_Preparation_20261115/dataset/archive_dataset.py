"""Read indexed original photographs and annotations directly from their ZIPs."""
import json
from pathlib import Path
import zipfile


class ArchiveDataset:
    def __init__(self, root):
        self.root = Path(root)
        self.archives = json.loads((self.root / 'archives.json').read_text())
        self._zips = {}

    def iter_species(self, code, include_flagged=False):
        paths = list(self.root.glob(f'{str(code).zfill(2)}_*/sources.jsonl'))
        if len(paths) != 1:
            raise ValueError(f'Expected one species manifest for {code}, found {len(paths)}')
        with paths[0].open() as f:
            for line in f:
                row = json.loads(line)
                if include_flagged or not row['quality_flags']:
                    yield row

    def _archive(self, archive_id):
        key = str(archive_id)
        if key not in self._zips:
            self._zips[key] = zipfile.ZipFile(self.archives[key]['path'])
        return self._zips[key]

    def read_sample(self, row):
        image_bytes = self._archive(row['image_archive_id']).read(row['image_member'])
        metadata = json.loads(self._archive(row['label_archive_id']).read(row['label_member']))
        return image_bytes, metadata

    def close(self):
        for z in self._zips.values():
            z.close()
        self._zips.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
