"""
Cuts the printed originals of the article's main-text figures (Fig. 1-6) and tables (Table 1-4) out of rendered pages of
the published PDF (Nir & Deouell, 2026, Behavior Research Methods 58:109), for the side-by-side comparison report.

The pages come from comparison_render_pdf.ps1 (page_NN.png). Boxes are in the coordinates of a 1665 px wide view of a page
(the size the pages were inspected at), scaled to the real width, then trimmed to their non-white content plus a margin.
A table's crop includes its printed caption; a figure's does not.

Run: python -m analysis._phase_e.article_reproduction.comparison_published_crops <pages_dir> <out_dir>
"""
import os
import sys
from typing import Dict, Tuple

from PIL import Image, ImageChops

VIEW_WIDTH = 1665
PAD = 14
# item -> (page number, (x0, y0, x1, y1) in view coordinates)
BOXES: Dict[str, Tuple[int, Tuple[int, int, int, int]]] = {
    "table1": (3, (138, 525, 1528, 1022)),
    "fig1": (3, (138, 1083, 1528, 1885)),
    "table2": (5, (138, 165, 1528, 728)),
    "table3": (7, (138, 1495, 1528, 2008)),
    "fig2": (8, (138, 150, 1528, 1555)),
    "fig3": (9, (138, 150, 1528, 935)),
    "table4": (10, (138, 165, 1528, 950)),
    "fig4": (11, (138, 960, 1528, 1740)),
    "fig5": (12, (138, 150, 1528, 935)),
    "fig6": (13, (138, 1235, 1528, 1805)),
}


def trim(im: Image.Image) -> Image.Image:
    background = Image.new(im.mode, im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, background).convert("L").point(lambda v: 255 if v > 24 else 0).getbbox()
    if bbox is None:
        return im
    x0, y0, x1, y1 = bbox
    return im.crop((max(0, x0 - PAD), max(0, y0 - PAD), min(im.width, x1 + PAD), min(im.height, y1 + PAD)))


def main(pages_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, (page, box) in BOXES.items():
        im = Image.open(os.path.join(pages_dir, f"page_{page:02d}.png")).convert("RGB")
        scale = im.width / VIEW_WIDTH
        crop = trim(im.crop(tuple(round(v * scale) for v in box)))
        target = os.path.join(out_dir, f"{name}.png")
        crop.save(target)
        print(f"{name}: page {page}, {crop.width} x {crop.height} px -> {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
