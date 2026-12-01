"""OPTIONAL, run separately (si_native.py does not call it). It was applied to the beeswarm figure of the saved fit: the shipped
SI_new_axis_spacefold_beeswarm.pdf matches the corrected_sha256 in results/spacefold_cartography/si_auto/render_history/beeswarm_label/LABEL_FIX.json.

Add only the existing CoSpaceFold axis label to an existing two-page PDF.

Preserves the source PDF and its vector drawing streams; no scientific data or
plotting calculation is run. The original off-page R labels are not deleted.
"""
import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

LABEL = 'CoSpaceFold auto coordinate'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source', type=Path)
    ap.add_argument('outdir', type=Path)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    original = args.outdir / 'SI_new_axis_spacefold_beeswarm.original.pdf'
    destination = args.outdir / 'SI_new_axis_spacefold_beeswarm.pdf'
    if original.exists() or destination.exists():
        raise FileExistsError('Review directory already contains a PDF; use a fresh directory.')
    shutil.copy2(args.source, original)
    original_sha = sha(original)
    source = PdfReader(original)
    assert len(source.pages) == 2
    writer = PdfWriter()
    for page in source.pages:
        assert [float(x) for x in page.mediabox] == [0., 0., 864., 360.]
        overlay_bytes = io.BytesIO()
        label_canvas = canvas.Canvas(overlay_bytes, pagesize=(864, 360))
        label_canvas.saveState()
        label_canvas.translate(12, 232)
        label_canvas.rotate(90)
        label_canvas.setFont('Helvetica', 10)
        label_canvas.drawCentredString(0, 0, LABEL)
        label_canvas.restoreState()
        label_canvas.save()
        overlay_bytes.seek(0)
        page.merge_page(PdfReader(overlay_bytes).pages[0])
        writer.add_page(page)
    with destination.open('wb') as stream:
        writer.write(stream)
    assert sha(original) == original_sha
    report = {
        'operation': 'vector PDF overlay only',
        'source_sha256': original_sha,
        'corrected_sha256': sha(destination),
        'label': LABEL,
        'label_x_pt': 12,
        'label_center_y_pt': 232,
        'rotation_degrees': 90,
        'font': 'Helvetica',
        'font_size_pt': 10,
        'pages': 2,
        'page_size_pt': [864, 360],
        'data_or_curves_changed': False,
        'native_manifests_modified': False,
    }
    (args.outdir / 'LABEL_FIX.json').write_text(json.dumps(report, indent=2) + '\n')
    print(destination)

if __name__ == '__main__':
    main()
