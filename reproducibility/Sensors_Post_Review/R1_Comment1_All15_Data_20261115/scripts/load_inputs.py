"""Minimal input readers; do not replace original E2E photos with leaf crops."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def leaf_split(species_code, direction, split, all_available_sparse=False):
    if direction not in ['L_to_B', 'B_to_L'] or split not in ['train', 'validation', 'test', 'gap']:
        raise ValueError('Unknown direction or split')
    directory = 'folds_all_available_sparse' if all_available_sparse else 'folds'
    path = ROOT / directory / (str(species_code).zfill(2) + '_' + direction) / (split + '.jsonl')
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def e2e_sources():
    with (ROOT / 'e2e/evaluation_manifest.jsonl').open() as stream:
        for line in stream:
            yield json.loads(line)


class OriginalPhotos:
    """Context-managed archive cache. Original JPEG bytes retain full resolution."""
    def __init__(self):
        self.archives = {}

    def original_jpeg(self, source):
        archive_path = source['image_archive']
        if archive_path not in self.archives:
            self.archives[archive_path] = zipfile.ZipFile(archive_path)
        payload = self.archives[archive_path].read(source['image_member'])
        if 'image_sha256' in source:
            assert hashlib.sha256(payload).hexdigest() == source['image_sha256']
        if 'source_bytes' in source:
            assert len(payload) == source['source_bytes']
        return payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for archive in self.archives.values():
            archive.close()
