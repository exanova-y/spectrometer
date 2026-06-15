"""
Live spectrum plot for Ocean Optics USB2000(+) using matplotlib.

Run (after closing any REPL/process that holds the device open):
    uv run python livespec_mpl.py

The x-axis (wavelengths) is fixed device calibration and never changes.
The y-axis (intensities) updates live as light hits the detector.
"""

import csv
import signal
import sys
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.signal import find_peaks
from seabreeze.spectrometers import Spectrometer

INTEGRATION_US = 100_000   # 100 ms integration time
REFRESH_MS = 120           # plot refresh interval (>= integration time)
LOG_INTERVAL_S = 2.0       # how often to log peaks
N_PEAKS = 3                # number of top peaks to log
PEAK_MIN_DISTANCE = 10     # min separation between peaks (in pixels)
LOG_FILE = "peaks.csv"

# Plot view range (nm). Data exists from ~340 nm upward on this unit.
VIEW_MIN_NM = 340.0
VIEW_MAX_NM = None          # None -> use the device's max wavelength

# Fixed reference markers (nm). Tune to your lines of interest.
BLUE_NM = 450.0
RED_NM = 650.0

# Dynamic significance: a peak counts only if it stands out from the
# overall distribution. Both criteria below must be satisfied.
SIGNIFICANCE_SIGMA = 5.0     # height must exceed median + this*robust_sigma
PROMINENCE_FRAC = 0.05       # prominence must exceed this fraction of dynamic range


def top_peaks(wl, y, n=N_PEAKS):
    """Return up to n (wavelength, intensity) pairs for peaks that are
    statistically significant relative to the whole spectrum.

    Significance is judged against the distribution of the current frame:
      - baseline = median(y)
      - robust noise sigma = 1.4826 * MAD
      - a peak must rise above baseline + SIGNIFICANCE_SIGMA*sigma
      - and have prominence above PROMINENCE_FRAC of the dynamic range
    This adapts to the signal level so it works for dim and bright frames.
    """
    baseline = np.median(y)
    mad = np.median(np.abs(y - baseline))
    sigma = 1.4826 * mad if mad > 0 else (y.std() or 1.0)

    height_thresh = baseline + SIGNIFICANCE_SIGMA * sigma
    dynamic_range = float(y.max() - baseline)
    prominence_thresh = max(PROMINENCE_FRAC * dynamic_range, SIGNIFICANCE_SIGMA * sigma)

    idx, _ = find_peaks(
        y,
        height=height_thresh,
        distance=PEAK_MIN_DISTANCE,
        prominence=prominence_thresh,
    )
    if idx.size == 0:
        return []
    # sort surviving peaks by intensity, descending, keep top n
    order = np.argsort(y[idx])[::-1][:n]
    top = idx[order]
    return [(float(wl[i]), float(y[i])) for i in top]


def main():
    spec = Spectrometer.from_first_available()
    print(f"Connected: {spec.model}  S/N {spec.serial_number}")
    spec.integration_time_micros(INTEGRATION_US)

    # Always release the USB device cleanly, even on SIGTERM/SIGINT.
    # A hard kill that skips this leaves the device stuck and the next
    # open() will hang until the cable is physically replugged.
    def _cleanup(*_a):
        try:
            log_fh.close()
        except Exception:
            pass
        try:
            spec.close()
            print("Spectrometer closed.")
        except Exception:
            pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    wl = spec.wavelengths()

    # open the peak log (CSV) and write a header
    log_fh = open(LOG_FILE, "a", newline="")
    log_writer = csv.writer(log_fh)
    if log_fh.tell() == 0:
        header = ["timestamp"]
        for k in range(1, N_PEAKS + 1):
            header += [f"peak{k}_nm", f"peak{k}_counts"]
        log_writer.writerow(header)
        log_fh.flush()
    print(f"Logging top {N_PEAKS} peaks every {LOG_INTERVAL_S:g}s -> {LOG_FILE}")

    fig, ax = plt.subplots(figsize=(10, 5))
    (line,) = ax.plot(wl, spec.intensities(), lw=1)
    (peak_marks,) = ax.plot([], [], "kv", ms=9, label="significant peaks")

    # fixed reference wavelength markers
    ax.axvline(BLUE_NM, color="blue", ls="--", lw=1.2, alpha=0.8,
               label=f"blue {BLUE_NM:g} nm")
    ax.axvline(RED_NM, color="red", ls="--", lw=1.2, alpha=0.8,
               label=f"red {RED_NM:g} nm")

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity (counts)")
    ax.set_title(f"{spec.model} live spectrum")
    ax.set_xlim(VIEW_MIN_NM, VIEW_MAX_NM if VIEW_MAX_NM is not None else wl[-1])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    # text labels that follow each dynamic peak
    peak_labels = []

    last_log = [0.0]  # mutable holder for closure

    def update(_frame):
        try:
            y = spec.intensities(correct_dark_counts=True)
        except Exception as e:
            print("read error:", e)
            return (line, peak_marks)
        line.set_ydata(y)
        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)

        now = time.monotonic()
        if now - last_log[0] >= LOG_INTERVAL_S:
            last_log[0] = now
            peaks = top_peaks(wl, y)
            ts = datetime.now().isoformat(timespec="milliseconds")
            row = [ts]
            for nm, counts in peaks:
                row += [f"{nm:.3f}", f"{counts:.1f}"]
            # pad missing peaks so columns stay aligned
            row += [""] * (1 + 2 * N_PEAKS - len(row))
            log_writer.writerow(row)
            log_fh.flush()

            summary = ", ".join(f"{nm:.1f}nm={c:.0f}" for nm, c in peaks) or "none"
            print(f"[{ts}] significant peaks: {summary}")

            # update markers
            if peaks:
                peak_marks.set_data([p[0] for p in peaks], [p[1] for p in peaks])
            else:
                peak_marks.set_data([], [])

            # refresh per-peak wavelength text labels
            for t in peak_labels:
                t.remove()
            peak_labels.clear()
            for nm, counts in peaks:
                peak_labels.append(
                    ax.annotate(f"{nm:.1f} nm", xy=(nm, counts),
                                xytext=(0, 8), textcoords="offset points",
                                ha="center", fontsize=8, color="black")
                )

        return (line, peak_marks, *peak_labels)

    _anim = FuncAnimation(fig, update, interval=REFRESH_MS, blit=False, cache_frame_data=False)

    try:
        plt.show()
    finally:
        try:
            log_fh.close()
        except Exception:
            pass
        spec.close()
        print("Spectrometer closed.")


if __name__ == "__main__":
    main()
