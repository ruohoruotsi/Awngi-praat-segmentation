"""Analytic release-burst detector for stop consonants.

Super-flux style (madmom-inspired) positive spectral difference, re-implemented
at speech transient time-scales. Analytic DSP only - no SSL representations.

Signal chain:
  1. Hann frames (default 5 ms, hop ~2.3 ms), rfft magnitudes
  2. flux[t] = sum_b max(0, |S[t+1,b]| - |S[t,b]|) * w(f)
     with w(f) = 0 below fc0 (500 Hz), linear ramp to 1 at fc1 (1.5 kHz)
  3. two-stage adaptive threshold: global median + k*MAD, then a local
     +/-0.5 s baseline around each surviving peak
  4. peak picking: min inter-candidate gap, duration veto (2-150 ms)
  5. onset = rising edge, offset = last active frame (2-frame gap tolerance)
  6. confidence = score / (score + 10) clipped to [0, 1]

Current defaults (calibrated on the 1011 word-initial pilot, 2026-11-25):
frame_ms=5.0, hop_ms=2.3, fc0=500.0, fc1=1500.0, k=2.5, min_gap_s=0.05,
min_burst_ms=2.0, max_burst_ms=150.0
"""

import argparse
import csv
import os
import sys
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import textgrids
from scipy.signal import find_peaks

from .textgrid import _interval_tier, read_grid, write_grid


@dataclass
class Burst:
    onset_s: float
    offset_s: float
    duration_ms: float
    score: float
    peak_flux: float
    confidence: float


def _median_mad(v):
    """Return (median, MAD) of ``v``; MAD floored to a tiny value if 0."""
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    return med, (mad if mad > 0.0 else 1e-9)


def burst_flux(x, sr, frame_ms=5.0, hop_ms=2.3, fc0=500.0, fc1=1500.0):
    """High-pass-weighted positive spectral flux.

    Returns (times, flux): ``times`` are the frame-center times (seconds) of
    the frames that have a successor, so ``len(times) == len(flux)``.
    """
    frame = max(16, int(round(frame_ms / 1000.0 * sr)))
    hop = max(1, int(round(hop_ms / 1000.0 * sr)))
    if len(x) < frame * 2:
        return np.array([]), np.array([])
    n_frames = 1 + (len(x) - frame) // hop
    win = np.hanning(frame)
    S = np.empty((n_frames, frame // 2 + 1))
    for i in range(n_frames):
        S[i] = np.abs(np.fft.rfft(x[i * hop:i * hop + frame] * win))
    freqs = np.fft.rfftfreq(frame, d=1.0 / sr)
    w = np.clip((freqs - fc0) / (fc1 - fc0), 0.0, 1.0)
    flux = np.maximum(0.0, S[1:] - S[:-1]) @ w
    times = (np.arange(len(flux)) * hop + frame / 2.0) / sr
    return times, flux


def detect_bursts(x, sr, frame_ms=5.0, hop_ms=2.3, fc0=500.0, fc1=1500.0,
                  k=2.5, min_gap_s=0.05, min_burst_ms=2.0, max_burst_ms=150.0):
    """Detect stop-release bursts in ``x``; return ``Burst``s sorted by onset."""
    times, flux = burst_flux(x, sr, frame_ms, hop_ms, fc0, fc1)
    n = len(flux)
    if n < 4:
        return []
    frame_s = max(16, int(round(frame_ms / 1000.0 * sr))) / sr
    hop_s = max(1, int(round(hop_ms / 1000.0 * sr))) / sr

    med_g, mad_g = _median_mad(flux)
    thr_g = max(med_g + k * mad_g, 5.0 * med_g)
    peaks, _ = find_peaks(flux, height=thr_g)

    keep = []
    for i in sorted(peaks, key=lambda j: -flux[j]):
        if all(abs(times[i] - times[j]) >= min_gap_s for j in keep):
            keep.append(i)

    bursts = []
    for i in keep:
        local = flux[(times >= times[i] - 0.5) & (times <= times[i] + 0.5)]
        base, mad_l = _median_mad(local)
        thr_l = base + k * mad_l
        if flux[i] <= thr_l:
            continue
        a = b = i
        gap = 0
        while a - 1 >= 0:
            if flux[a - 1] > thr_l:
                a -= 1
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
                a -= 1
        gap = 0
        while b + 1 < n:
            if flux[b + 1] > thr_l:
                b += 1
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
                b += 1
        while a < i and flux[a] <= thr_l:
            a += 1
        while b > i and flux[b] <= thr_l:
            b -= 1
        dur_ms = (times[b] - times[a] + frame_s) * 1000.0
        if not (min_burst_ms <= dur_ms <= max_burst_ms):
            continue
        onset = times[a]
        for j in range(a - 1, -1, -1):
            if flux[j] <= base + mad_l:
                onset = times[j] + hop_s
                break
        offset = times[b]
        peak_flux = float(flux[i])
        score = (peak_flux - base) / mad_l
        confidence = float(np.clip(score / (score + 10.0), 0.0, 1.0))
        bursts.append(Burst(float(onset), float(offset),
                            max(0.0, offset - onset) * 1000.0, float(score),
                            peak_flux, confidence))
    bursts.sort(key=lambda b: b.onset_s)
    best = {}
    for b in bursts:
        key = (b.onset_s, max(b.offset_s, b.onset_s + 0.005))
        if key not in best or b.score > best[key].score:
            best[key] = b
    merged = []
    for b in sorted(best.values(), key=lambda b: b.onset_s):
        hi = max(b.offset_s, b.onset_s + 0.005)
        if merged and b.onset_s < max(merged[-1].offset_s,
                                       merged[-1].onset_s + 0.005) + 1e-9:
            continue
        merged.append(b)
    return merged


def load_audio(path):
    """Read ``path`` as float64 mono audio (channel mean) and its sample rate."""
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def _co_located_grid(wav):
    """Return the case-insensitively matched <stem>.TextGrid next to ``wav``."""
    d = os.path.dirname(os.path.abspath(wav))
    want = (os.path.splitext(os.path.basename(wav))[0] + ".textgrid").lower()
    for fn in os.listdir(d):
        if fn.lower() == want:
            return os.path.join(d, fn)
    return None


def write_proposed_grid(in_grid_path, out_path, bursts):
    """Copy every input tier as-is and add one burst-proposal tier.

    The new tier spans exactly the input grid's [xmin, xmax]; candidates
    outside that span are dropped. The tier is named ``burst_auto`` when the
    input already has a ``burst`` tier, else ``burst`` (with a numeric suffix
    if that name is also taken); it holds a box [onset, max(offset, onset+5 ms)]
    per burst, labelled ``<consonant>_br`` when the onset sits inside or within
    100 ms of a labelled box of the input's ``consonant`` tier, else as the
    confidence. The tier is inserted just before ``VOT`` when present, else
    appended. Existing tiers are never modified or overwritten.
    """
    grid = read_grid(in_grid_path)
    first = next(iter(grid.values()))
    x0 = float(first[0].xmin)
    x1 = float(first[-1].xmax)
    base_name = "burst_auto" if "burst" in grid else "burst"
    name, i = base_name, 2
    while name in grid:
        name = "%s_%d" % (base_name, i)
        i += 1
    consonants = []
    if "consonant" in grid:
        consonants = [iv for iv in grid["consonant"] if str(iv.text).strip()]
    spans = []
    for b in bursts:
        lo, hi = b.onset_s - x0, max(b.offset_s, b.onset_s + 0.005) - x0
        if hi <= lo or hi <= 0.0 or lo >= x1 - x0:
            continue
        lab = "%.2f" % b.confidence
        for iv in consonants:
            if iv.xmin - 0.1 <= b.onset_s <= iv.xmax + 0.1:
                lab = str(iv.text).strip() + "_br"
                break
        spans.append((lo, hi, lab))
    new_tier = _interval_tier(x1 - x0, spans)
    if x0:
        for iv in new_tier:
            iv.xmin += x0
            iv.xmax += x0
    out = textgrids.TextGrid()
    placed = False
    for n in grid:
        if n == "VOT" and not placed:
            out[name] = new_tier
            placed = True
        out[n] = grid[n]
    if not placed:
        out[name] = new_tier
    write_grid(out, out_path)
    return out_path


def main(argv=None):
    p = argparse.ArgumentParser(description="Detect stop-release bursts.")
    p.add_argument("wav")
    p.add_argument("--out", required=True)
    p.add_argument("--fc0", type=float, default=500.0)
    p.add_argument("--fc1", type=float, default=1500.0)
    p.add_argument("--k", type=float, default=2.5)
    p.add_argument("--min-gap", type=float, default=0.05, dest="min_gap")
    p.add_argument("--min-burst-ms", type=float, default=2.0, dest="min_burst_ms")
    p.add_argument("--max-burst-ms", type=float, default=150.0, dest="max_burst_ms")
    p.add_argument("--no-grid", action="store_true", dest="no_grid")
    a = p.parse_args(argv)

    if not os.path.isfile(a.wav):
        p.error("wav file not found: %s" % a.wav)
    if not a.fc1 > a.fc0:
        p.error("--fc1 must be greater than --fc0")

    x, sr = load_audio(a.wav)
    bursts = detect_bursts(x, sr, fc0=a.fc0, fc1=a.fc1, k=a.k,
                           min_gap_s=a.min_gap, min_burst_ms=a.min_burst_ms,
                           max_burst_ms=a.max_burst_ms)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.wav))[0]
    csv_path = os.path.join(a.out, stem + "_bursts.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_onset_s", "t_offset_s", "duration_ms", "score",
                    "peak_flux", "confidence"])
        for b in bursts:
            w.writerow([b.onset_s, b.offset_s, b.duration_ms, b.score,
                        b.peak_flux, b.confidence])
    grid_out = None
    if not a.no_grid:
        grid_in = _co_located_grid(a.wav)
        if grid_in is not None:
            grid_out = os.path.join(a.out, stem + "_proposed.TextGrid")
            write_proposed_grid(grid_in, grid_out, bursts)
    print("%d candidate burst(s) in %s; csv: %s; grid: %s"
          % (len(bursts), a.wav, csv_path, grid_out or "skipped"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
