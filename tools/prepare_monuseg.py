"""Convert the authorized MoNuSeg archive's XML polygons to binary masks."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smallmedseg.data import discover_pairs, inspect_pairs, split_pairs, write_manifest


def prepare(archive: Path) -> None:
    destination = ROOT / 'data/raw/monuseg'
    for folder in ('images', 'masks', 'annotations'):
        (destination / folder).mkdir(parents=True, exist_ok=True)
    audit = []
    previews = []
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.startswith('__MACOSX/')]
        xmls = {Path(n).stem: n for n in names if n.endswith('.xml')}
        images = sorted(n for n in names if Path(n).suffix.lower() in {'.tif', '.tiff'})
        assert set(xmls) == {Path(n).stem for n in images}, 'Unpaired image/XML'
        for name in images:
            stem = Path(name).stem
            image = Image.open(io.BytesIO(z.read(name))).convert('RGB')
            xml_bytes = z.read(xmls[stem])
            root = ET.fromstring(xml_bytes)
            mask = Image.new('L', image.size, 0)
            draw = ImageDraw.Draw(mask)
            regions = root.findall('.//Region')
            skipped_regions = []
            # NegativeROA is a hole: subtract after filling all positive polygons.
            for negative in (False, True):
                for region in regions:
                    if (region.get('NegativeROA', '0') == '1') != negative:
                        continue
                    vertices = [(float(v.attrib['X']), float(v.attrib['Y']))
                                for v in region.findall('./Vertices/Vertex')]
                    if len(vertices) < 3:
                        skipped_regions.append({'region_id': region.get('Id'), 'vertices': len(vertices)})
                        continue
                    if not all(np.isfinite(x) and np.isfinite(y) for x, y in vertices):
                        raise ValueError(f'{stem}: nonfinite coordinates')
                    draw.polygon(vertices, fill=0 if negative else 255)
            image.save(destination / 'images' / f'{stem}.png')
            mask.save(destination / 'masks' / f'{stem}_mask.png')
            (destination / 'annotations' / f'{stem}.xml').write_bytes(xml_bytes)
            foreground = np.asarray(mask) > 0
            audit.append({'image_id': stem, 'patient_id': '-'.join(stem.split('-')[:3]).lower(),
                          'width': image.width, 'height': image.height,
                          'positive_polygons': sum(r.get('NegativeROA', '0') != '1' for r in regions),
                          'negative_polygons': sum(r.get('NegativeROA') == '1' for r in regions),
                          'skipped_degenerate_regions': skipped_regions,
                          'foreground_fraction': float(foreground.mean()),
                          'microns_per_pixel': root.get('MicronsPerPixel')})
            if len(previews) < 6:
                rgb = np.asarray(image).copy()
                rgb[foreground] = (0.55 * rgb[foreground] + 0.45 * np.array([255, 0, 0])).astype('uint8')
                tile = Image.new('RGB', (600, 320), 'white')
                tile.paste(image.resize((300, 300)), (0, 20))
                tile.paste(Image.fromarray(rgb).resize((300, 300)), (300, 20))
                ImageDraw.Draw(tile).text((5, 3), stem, fill='black')
                previews.append(tile)
    # This archive contains one image per TCGA participant. Fail if it changes.
    assert len({r['patient_id'] for r in audit}) == len(audit), 'Repeated patient: group before splitting'
    pairs = discover_pairs(destination / 'images', destination / 'masks')
    warnings = inspect_pairs(pairs)
    rows = split_pairs(pairs, seed=42)
    for row in rows:
        row['case_id'] = '-'.join(Path(row['image']).stem.split('-')[:3]).lower()
    output = ROOT / 'data/processed/monuseg'
    write_manifest(rows, output / 'manifest.csv')
    provenance = {
        'source': 'https://drive.google.com/file/d/1ZgqFJomqQGNnsx7w7QBzQQMVA16lbVCA/view',
        'official_source_page': 'https://monuseg.grand-challenge.org/Data/',
        'license_as_stated_on_official_page': 'CC BY-NC-SA 4.0',
        'prepared_utc': datetime.now(timezone.utc).isoformat(),
        'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'archive_bytes': archive.stat().st_size,
        'observed_pairs': len(audit),
        'source_discrepancy': 'Official page describes 30 images; downloaded linked archive contains 37 paired images/XMLs. All 37 included; not claimed to reproduce original 30-image benchmark.',
        'conversion': 'PIL polygon rasterization at native size; union positive regions then subtract NegativeROA holes; binary PNG; no normalization of coordinates',
        'grouping': 'TCGA participant ID (first three hyphen-separated fields); verified one image per participant',
        'split_seed': 42, 'counts': dict(Counter(row['split'] for row in rows)),
        'annotation_warnings': warnings, 'cases': audit,
    }
    (output / 'audit.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    grid = Image.new('RGB', (1200, 960), 'white')
    for i, tile in enumerate(previews):
        grid.paste(tile, ((i % 2) * 600, (i // 2) * 320))
    grid.save(output / 'annotation_preview.png')
    print(json.dumps({k: v for k, v in provenance.items() if k != 'cases'}, indent=2))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data/downloads/MoNuSeg 2018 Training Data.zip')
