"""
Cuts the published main-text figures (Fig. 1-6) and tables (Table 1-4) out of rendered pages of the published PDF
(Nir & Deouell, 2026, Behavior Research Methods 58:109), for the side-by-side comparison report, and reads the median dots of the
published Fig. 6 off its crop.

The pages come from comparison_render_pdf.ps1 (page_NN.png). Boxes are in the coordinates of a 1665 px wide view of a page
(the size the pages were inspected at), scaled to the real width, then trimmed to their non-white content plus a margin.
A table's crop includes its printed caption; a figure's does not.

Run: python -m analysis._phase_e.article_reproduction.comparison_published_crops <pages_dir> <out_dir>
"""
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageChops
from scipy import ndimage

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


# Fig. 6: the colors the article draws each detector's median dots in (measured off the published figure); "annotator" is the other human
# rater (MN for GT RA, RA for GT MN), "all" the dots that pool the detectors
FIG6_COLORS = {"ivt": (46, 145, 229), "ivvt": (225, 95, 153), "idt": (28, 167, 28), "idvt": (251, 13, 13), "engbert": (218, 22, 255),
               "nh": (34, 42, 42), "remodnav": (182, 129, 0), "all": (0, 156, 138), "annotator": (183, 172, 168)}
FIG6_GRIDLINE = (211, 211, 211)       # the figure's gridlines: d' = 0, 2, 4, 6 in each of its two rows (GT RA above, GT MN below)


def read_fig6_medians(path: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """ The median d' dots of the published Fig. 6 (saccades), read off its crop: {gt: {boundary: {detector: d'}}}, the detectors keyed as in
    comparison_figures. The d' scale comes from the gridlines; a dot is the centre of the blob of its color that survives a 9 px opening, which
    removes the thin per-recording lines and the line that joins the onset dot to the offset dot. Every color must give exactly one onset and
    one offset dot in each row, or the read fails rather than guesses. """
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    height = im.shape[0]
    rows = np.where((np.abs(im - np.array(FIG6_GRIDLINE)).max(axis=2) < 14).mean(axis=1) > 0.35)[0]
    lines = [float(g.mean()) for g in np.split(rows, np.where(np.diff(rows) > 4)[0] + 1) if len(g)]
    assert len(lines) == 8, f"expected 8 gridlines in the Fig. 6 crop, found {len(lines)}"
    scale = {gt: np.polyfit(lines[4 * i:4 * i + 4], [6.0, 4.0, 2.0, 0.0], 1) for i, gt in enumerate(("RA", "MN"))}
    medians: Dict[str, Dict[str, Dict[str, float]]] = {gt: {"onset": {}, "offset": {}} for gt in ("RA", "MN")}
    for det, rgb in FIG6_COLORS.items():
        mask = ndimage.binary_opening(np.abs(im - np.array(rgb)).max(axis=2) < (45 if det == "all" else 40), structure=np.ones((9, 9)))
        labeled, n = ndimage.label(mask)
        dots: Dict[str, List[Tuple[float, float]]] = {"RA": [], "MN": []}
        for i in range(1, n + 1):
            ys, xs = np.where(labeled == i)
            if len(ys) >= 40:
                dots["RA" if ys.mean() < height / 2 else "MN"].append((float(xs.mean()), float(ys.mean())))
        for gt, found in dots.items():
            assert len(found) == 2, f"expected an onset and an offset dot for {det}, GT {gt}; found {len(found)}"
            key = {"RA": "MN", "MN": "RA"}[gt] if det == "annotator" else det
            for boundary, (_x, y) in zip(("onset", "offset"), sorted(found)):
                medians[gt][boundary][key] = float(np.polyval(scale[gt], y))
    return medians


def main(pages_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, (page, box) in BOXES.items():
        im = Image.open(os.path.join(pages_dir, f"page_{page:02d}.png")).convert("RGB")
        scale = im.width / VIEW_WIDTH
        crop = trim(im.crop(tuple(round(v * scale) for v in box)))
        target = os.path.join(out_dir, f"{name}.png")
        crop.save(target)
        print(f"{name}: page {page}, {crop.width} x {crop.height} px -> {target}")
    print("Fig. 6 median dots:", read_fig6_medians(os.path.join(out_dir, "fig6.png")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
