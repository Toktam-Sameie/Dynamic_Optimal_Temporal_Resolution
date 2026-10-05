"""
Digitizes the example temporal-scale curve shown in Figure 1, panel f of
Split_merge_paper_v2.pdf (the paper this whole project is trying to
compare attention timescales against) -- see conversation record: "extract
the curve values from Split_merge_paper_v2.pdf figure 1, panel f ... only
the pattern is important since we wanna quantify the correlation."

Panel f shows one example Integration-Split "Time Scale (ms)" trajectory
(mean +/- SEM across 25 optimization runs) over a 0-250ms post-stimulus
window: it starts high (~125ms, coarse/slow), contracts rapidly to a sharp
minimum (~30ms) around t~70-90ms, then re-expands back to a plateau
(~78ms) by trial end. This is the paper's own U-shape and is exactly the
independent "ground truth timescale pattern" this project needs to compare
learned-attention U-shapes against -- see
[[transformer-project-attention-analysis-progress]].

Method (pixel digitization, not OCR'd numbers -- the paper does not
tabulate this curve anywhere):
  1. Render the PDF's Figure 1 page (page 3) at 600dpi via ghostscript.
  2. Crop to panel f using pixel offsets determined once by visual
     inspection of that render (PANEL_F_ROW_*, PANEL_F_COL_* below) --
     these are specific to this PDF's page 3 layout and would need
     re-picking for a different figure/paper.
  3. Within that crop, locate the axis lines (long runs of near-black
     pixels) and the y/x tick-label text clusters ("130"/"30" and
     "0"/"250") to build a pixel -> data-unit calibration.
  4. Trace the dark-navy curve (a distinct, saturated blue, easily
     separated from the lighter-blue SEM shading and the black axis/text)
     column by column, taking the median matching row per column.
  5. Resample the traced (time_ms, timescale_ms) curve onto the SAME
     25 x 10ms bin centers (5, 15, ..., 245) that
     scripts/plot_windowed_attention_width.py uses for
     attention_width_windowed_summary.npz's excess_windowed -- so it can
     be correlated head-for-head against real attention curves with no
     further interpolation needed.

This is a rough, single-example-curve digitization, not a precise data
extraction -- per the conversation record, only the *pattern* (contracts
early, sharp minimum ~70-90ms, re-expands) matters, not exact millisecond
values. Do not cite the resampled numbers below as if they were the
paper's real underlying data.

ADDITIVE ONLY: reads the existing PDF, writes:
  results/attention/paper_fig1f_crop.png       (the cropped source image, for audit)
  results/attention/paper_fig1f_digitized.npz  (raw traced points + resampled pattern)
  results/attention/paper_fig1f_digitized.png  (sanity-check overlay plot)

Usage:
    python scripts/digitize_paper_fig1f.py
"""
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(__file__)
PDF_PATH = os.path.join(HERE, "..", "Split_merge_paper_v2.pdf")
OUT_DIR = os.path.join(HERE, "..", "results", "attention")

FIGURE_PAGE = 3          # 1-indexed page containing Figure 1
RENDER_DPI = 600

# Pixel offsets, manually picked once from the 600dpi render of page 3,
# that crop down to just panel f (with a little margin). Specific to this
# PDF's layout -- see docstring above.
ROW_OFFSET, ROW_HEIGHT = 2000, 700
COL_OFFSET, COL_WIDTH = 2270, 1300

# Same 25 bin centers as attention_width_windowed_summary.npz's
# bin_centers_display (10ms bins spanning the 0-250ms trial).
BIN_CENTERS_MS = np.arange(5.0, 250.0, 10.0)


def render_and_crop():
    tmp_full = os.path.join(OUT_DIR, "_paper_fig1_page_full.png")
    subprocess.run(
        ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m",
         f"-r{RENDER_DPI}", f"-dFirstPage={FIGURE_PAGE}", f"-dLastPage={FIGURE_PAGE}",
         f"-sOutputFile={tmp_full}", PDF_PATH],
        check=True,
    )
    full = np.array(Image.open(tmp_full).convert("RGB"))
    crop = full[ROW_OFFSET:ROW_OFFSET + ROW_HEIGHT, COL_OFFSET:COL_OFFSET + COL_WIDTH]
    os.remove(tmp_full)
    crop_path = os.path.join(OUT_DIR, "paper_fig1f_crop.png")
    Image.fromarray(crop).save(crop_path)
    print(f"saved {crop_path}")
    return crop


def find_axis_lines(arr):
    black = (arr[:, :, 0] < 60) & (arr[:, :, 1] < 60) & (arr[:, :, 2] < 60)
    col_sums = black.sum(axis=0)
    row_sums = black.sum(axis=1)
    # y-axis: the tallest near-vertical black run; x-axis: the longest near-horizontal one
    y_axis_col = int(np.argmax(col_sums))
    x_axis_row = int(np.argmax(row_sums))
    y_rows = np.where(black[:, y_axis_col])[0]
    x_cols = np.where(black[x_axis_row, :])[0]
    return {
        "y_axis_col": y_axis_col, "y_axis_top": int(y_rows.min()), "y_axis_bottom": int(y_rows.max()),
        "x_axis_row": x_axis_row, "x_axis_left": int(x_cols.min()), "x_axis_right": int(x_cols.max()),
    }


def cluster_1d(idxs, gap=4):
    clusters, cur = [], [idxs[0]]
    for v in idxs[1:]:
        if v - cur[-1] <= gap:
            cur.append(v)
        else:
            clusters.append(cur)
            cur = [v]
    clusters.append(cur)
    return clusters


def calibrate(arr, axis):
    black = (arr[:, :, 0] < 80) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)

    # y tick labels ("130" top, "30" bottom): text strip just left of the y-axis
    y_strip = black[:, axis["y_axis_col"] - 49:axis["y_axis_col"] - 6]
    y_rows_txt = np.where(y_strip.any(axis=1))[0]
    y_clusters = [c for c in cluster_1d(y_rows_txt) if len(c) >= 3]
    y_clusters.sort(key=lambda c: (c[0] + c[-1]) / 2)
    row_130, row_30 = (y_clusters[0][0] + y_clusters[0][-1]) / 2, (y_clusters[-1][0] + y_clusters[-1][-1]) / 2

    # x-axis data range: the axis line itself spans exactly [0, 250]ms in this panel
    # (curve visibly starts/ends flush with the axis edges -- confirmed by inspection)
    col_0, col_250 = axis["x_axis_left"], axis["x_axis_right"]

    return row_130, row_30, col_0, col_250


def trace_curve(arr, axis, row_130, row_30, col_0, col_250):
    R, G, B = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    curve_mask = (R < 60) & (G < 60) & (B > 90) & (B - R > 40) & (B - G > 40)

    def row_to_value(row):
        return 130 + (row - row_130) * (30 - 130) / (row_30 - row_130)

    def col_to_time(col):
        return (col - col_0) / (col_250 - col_0) * 250.0

    times, values = [], []
    for col in range(col_0 + 1, col_250):
        rows = np.where(curve_mask[:, col])[0]
        if len(rows) == 0:
            continue
        times.append(col_to_time(col))
        values.append(row_to_value(float(np.median(rows))))
    return np.array(times), np.array(values)


def main():
    crop = render_and_crop()
    axis = find_axis_lines(crop)
    row_130, row_30, col_0, col_250 = calibrate(crop, axis)
    print(f"calibration: row(130ms)={row_130}, row(30ms)={row_30}, col(0ms)={col_0}, col(250ms)={col_250}")

    times, values = trace_curve(crop, axis, row_130, row_30, col_0, col_250)
    print(f"traced {len(times)} curve points, time range [{times.min():.1f}, {times.max():.1f}]ms, "
          f"value range [{values.min():.1f}, {values.max():.1f}]ms")

    order = np.argsort(times)
    times, values = times[order], values[order]
    pattern_25bin = np.interp(BIN_CENTERS_MS, times, values)

    print("\ndigitized pattern (resampled to the project's 25 x 10ms bins):")
    for t, v in zip(BIN_CENTERS_MS, pattern_25bin):
        print(f"  {t:6.1f} ms -> {v:6.2f} ms")

    out_npz = os.path.join(OUT_DIR, "paper_fig1f_digitized.npz")
    np.savez(out_npz, raw_times_ms=times, raw_values_ms=values,
             bin_centers_ms=BIN_CENTERS_MS, pattern_25bin=pattern_25bin)
    print(f"\nsaved {out_npz}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(times, values, color="0.6", lw=1, label="traced (raw pixels)")
    ax.plot(BIN_CENTERS_MS, pattern_25bin, "o-", color="navy", label="resampled (25 bins)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Time Scale (ms)")
    ax.set_title("Digitized Fig 1f (Split_merge_paper_v2.pdf)\npattern only -- not exact paper values")
    ax.legend()
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "paper_fig1f_digitized.png")
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
