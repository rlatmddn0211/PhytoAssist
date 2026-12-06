"""Read/decode one indexed original photograph per setup group (90 probes)."""
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import argparse
import json
from pathlib import Path
from PIL import Image
from archive_dataset import ArchiveDataset

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    output = ROOT / 'dataset/access_verification.json'
    previous = {}
    if args.retry_failed and output.exists():
        previous = {r['source_id']: r for r in json.loads(output.read_text())['records'] if r['ok']}
    records = []
    with ArchiveDataset(ROOT / 'dataset') as dataset:
        for i in range(1, 16):
            groups = set()
            for row in dataset.iter_species(f'{i:02d}'):
                if row['setup_group'] in groups:
                    continue
                groups.add(row['setup_group'])
                if row['source_id'] in previous:
                    records.append(previous[row['source_id']])
                    continue
                result = {'source_id': row['source_id'], 'setup_group': row['setup_group']}
                try:
                    payload, metadata = dataset.read_sample(row)
                    assert len(payload) == row['image_bytes']
                    assert metadata['info']['ClassID'] == row['setup_group']
                    assert metadata['plant']['Environment'] == row['environment']
                    name = metadata.get('picInfo', {}).get('ImageName')
                    if name and Path(name).stem != row['source_id']:
                        result['metadata_image_name_warning'] = name
                    with Image.open(BytesIO(payload)) as image:
                        image.load()
                        result.update({'size': list(image.size), 'mode': image.mode})
                    result.update({'ok': True, 'image_sha256': hashlib.sha256(payload).hexdigest()})
                except Exception as error:
                    result.update({'ok': False, 'error': repr(error)})
                records.append(result)
            assert len(groups) == 6
            print(f'CHECKED species {i:02d}: 6 groups', flush=True)
    result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'First indexed non-flagged source per setup group; not a full-corpus image integrity test.',
              'checked_images': len(records), 'successful_reads': sum(r['ok'] for r in records),
              'metadata_image_name_warnings': sum('metadata_image_name_warning' in r for r in records),
              'reused_successful_probes': len(previous),
              'model_inference_performed': False, 'records': records}
    (ROOT / 'dataset/access_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k,v in result.items() if k != 'records'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
