"""Read-only audit of AI Hub archives; writes only the audit output directory.

Does not extract the image corpus, alter the external disk, fit models, or run inference.
ZIP directory availability and JSON readability are audited; this is not a full image CRC audit.
"""
from pathlib import Path
from collections import Counter
import argparse
import json
import re
import sqlite3
import time
import unicodedata
import zipfile

OUT = Path(__file__).resolve().parent
PATTERN = re.compile(r'^N50-([AB])-(\d)-(\d{2})-([BL])-(\d)-([HV])-(\d{6})-(\d+)(.*)$')

def nfc(s):
    return unicodedata.normalize('NFC', s)

def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

def locate(volume):
    root = next(p for p in volume.iterdir() if p.name.startswith('065.'))
    data = next(next(root.iterdir()).iterdir())
    archives = []
    for split in ['Training', 'Validation']:
        for kind in (data / split).iterdir():
            if not kind.is_dir():
                continue
            for p in kind.iterdir():
                if p.is_file() and p.suffix.lower() == '.zip':
                    code = p.name[:2]
                    archives.append((p, code, True))
                elif p.is_dir() and nfc(p.name).startswith('압축풀기'):
                    for q in p.glob('*.zip'):
                        code = q.name[:2]
                        # Validation archives were moved here; training copies are secondary.
                        archives.append((q, code, split == 'Validation'))
    archives.append((data / 'Sublabel' / 'SbL.zip', 'SbL', True))
    archives.extend((p, 'aux', False) for p in volume.glob('*.zip'))
    return data, sorted(archives, key=lambda x: (x[1], str(x[0])))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--volume', type=Path, required=True,
                        help='Directory containing the AI Hub archive folders.')
    parser.add_argument('--parse-labels', action='store_true')
    args = parser.parse_args()
    data, archives = locate(args.volume.expanduser())
    db = sqlite3.connect(OUT / 'dataset_inventory.sqlite')
    db.executescript('''
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS archives (
      archive_id INTEGER PRIMARY KEY, path TEXT UNIQUE, kind TEXT, primary_copy INTEGER,
      bytes INTEGER, entries INTEGER, completed INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS members (
      archive_id INTEGER, member TEXT, stem TEXT, extension TEXT, bytes INTEGER, crc INTEGER,
      species TEXT, pot_group TEXT, place TEXT, treatment TEXT, view TEXT, day TEXT,
      PRIMARY KEY(archive_id,member));
    CREATE TABLE IF NOT EXISTS labels (
      archive_id INTEGER, member TEXT, stem TEXT, class_id TEXT, plant_name TEXT,
      environment TEXT, soil_state TEXT, place TEXT, capture_time TEXT, metadata_image TEXT,
      watering_time TEXT, irrigation_state TEXT, irrigation_amount REAL,
      high_soil_humidity REAL, low_soil_humidity REAL, annotation_count INTEGER,
      annotation_titles TEXT, annotation_ids TEXT, first_growth_date TEXT, caption INTEGER,
      resolution TEXT, parse_error TEXT, PRIMARY KEY(archive_id,member));
    ''')
    for index, (path, kind, primary) in enumerate(archives, 1):
        start = time.time()
        existing = db.execute('SELECT archive_id,completed FROM archives WHERE path=?', (str(path),)).fetchone()
        if existing and existing[1] >= (2 if args.parse_labels else 1):
            print(f'SKIP {index}/{len(archives)} {nfc(path.name)}', flush=True)
            continue
        db.execute('INSERT OR IGNORE INTO archives(path,kind,primary_copy,bytes) VALUES(?,?,?,?)',
                   (str(path), kind, int(primary), path.stat().st_size))
        aid = db.execute('SELECT archive_id FROM archives WHERE path=?', (str(path),)).fetchone()[0]
        counts = Counter()
        with zipfile.ZipFile(path) as z:
            entries = [i for i in z.infolist() if not i.is_dir() and '__MACOSX' not in i.filename]
            member_rows = []
            label_rows = []
            for i in entries:
                name = Path(i.filename).name
                if name.startswith('._'):
                    continue
                stem = Path(name).stem
                ext = Path(name).suffix.lower()
                counts[ext] += 1
                m = PATTERN.match(stem)
                species = pot = place = treatment = view = day = None
                if m:
                    typ, cat, species, place, treatment, view, day, _, _ = m.groups()
                    pot = '-'.join([typ, cat, species, place, treatment])
                member_rows.append((aid, i.filename, stem, ext, i.file_size, i.CRC,
                                    species, pot, place, treatment, view, day))
                if args.parse_labels and ext == '.json' and primary:
                    try:
                        d = json.loads(z.read(i))
                        inf = d.get('info', {})
                        plant = d.get('plant', {})
                        pic = d.get('picInfo', {})
                        water = d.get('watering', {})
                        sensors = d.get('sensor', {})
                        ann = d.get('annotations', [])
                        growth = plant.get('PlantHeight', []) or []
                        row = (aid, i.filename, stem, inf.get('ClassID'), plant.get('PlantName'),
                               plant.get('Environment'), plant.get('SoilState'), inf.get('Place'),
                               pic.get('ImageTakeDT'), pic.get('ImageName'), water.get('WateringTime'),
                               water.get('IrrigationState'), number(water.get('AmtIrrigation')),
                               number(sensors.get('HighSoilHumi')), number(sensors.get('LowSoilHumi')),
                               len(ann), json.dumps([a.get('plant_polygonTitle') for a in ann], ensure_ascii=False),
                               json.dumps(sorted(set(str(a.get('plant_id')) for a in ann)), ensure_ascii=False),
                               growth[0].get('date') if growth else None, int(bool(inf.get('ImageCaption'))),
                               pic.get('ImageResolution'), None)
                    except Exception as error:
                        row = (aid, i.filename, stem) + (None,) * 18 + (repr(error),)
                    label_rows.append(row)
                if len(member_rows) >= 1000:
                    db.executemany('INSERT OR REPLACE INTO members VALUES(?,?,?,?,?,?,?,?,?,?,?,?)', member_rows)
                    member_rows.clear()
                if len(label_rows) >= 500:
                    db.executemany('INSERT OR REPLACE INTO labels VALUES(' + ','.join(['?'] * 22) + ')', label_rows)
                    label_rows.clear()
            if member_rows:
                db.executemany('INSERT OR REPLACE INTO members VALUES(?,?,?,?,?,?,?,?,?,?,?,?)', member_rows)
            if label_rows:
                db.executemany('INSERT OR REPLACE INTO labels VALUES(' + ','.join(['?'] * 22) + ')', label_rows)
            db.execute('UPDATE archives SET entries=?, completed=? WHERE archive_id=?',
                       (len(entries), 2 if args.parse_labels else 1, aid))
            db.commit()
        print(f'{index}/{len(archives)} {kind} {nfc(path.name)} {dict(counts)} {time.time()-start:.1f}s', flush=True)
    db.executescript('''
    CREATE INDEX IF NOT EXISTS idx_member_stem ON members(stem);
    CREATE INDEX IF NOT EXISTS idx_member_group ON members(pot_group,day);
    CREATE INDEX IF NOT EXISTS idx_label_stem ON labels(stem);
    CREATE INDEX IF NOT EXISTS idx_label_class ON labels(class_id,capture_time);
    ''')
    db.commit()
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()
    print('FINISHED', OUT / 'dataset_inventory.sqlite', flush=True)

if __name__ == '__main__':
    main()
