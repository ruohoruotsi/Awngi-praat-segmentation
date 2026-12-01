"""Synthetic tests for the analytic burst detector (no real audio)."""

import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings("ignore")

SR = 44100


def make_tone(sr, f0, t_start, duration=2.0, amp=0.5):
    t = np.arange(int(sr * duration)) / sr
    x = np.zeros_like(t)
    m = t >= t_start
    x[m] = amp * np.sin(2 * np.pi * f0 * t[m])
    return x


def test_flux_silence_is_zero():
    from src.detect_bursts import burst_flux
    times, flux = burst_flux(np.zeros(44100 * 2), SR)
    assert len(times) == len(flux) > 100
    assert flux.max() == 0.0


def test_flux_spikes_at_tone_onset_then_decays():
    from src.detect_bursts import burst_flux
    x = make_tone(SR, 2000.0, t_start=0.5)
    times, flux = burst_flux(x, SR)
    peak_i = int(np.argmax(flux))
    assert 0.48 < times[peak_i] < 0.56
    assert flux[(times > 0.7) & (times < 2.0)].max() < 1e-3 * flux[peak_i]


def make_pulse(x, t0, dur=0.030, amp=0.5, seed=0):
    i0, i1 = int(t0 * SR), int((t0 + dur) * SR)
    x[i0:i1] = amp * np.random.default_rng(seed).normal(0, 1, i1 - i0)
    return x


def test_silence_no_detections():
    from src.detect_bursts import detect_bursts
    assert detect_bursts(np.zeros(SR * 2), SR) == []


def test_noise_pulse_detected():
    from src.detect_bursts import detect_bursts
    x = np.zeros(SR * 2)
    make_pulse(x, 1.000, dur=0.030)
    b = detect_bursts(x, SR)
    assert len(b) == 1, b
    assert abs(b[0].onset_s - 1.000) <= 0.005, b[0].onset_s
    assert abs(b[0].offset_s - 1.030) <= 0.010, b[0].offset_s
    assert 0.0 < b[0].confidence <= 1.0


def test_steady_tone_no_detections():
    from src.detect_bursts import detect_bursts
    assert detect_bursts(make_tone(SR, 2000.0, t_start=0.0, duration=2.0), SR) == []


def test_flux_highpass_suppresses_lowband():
    from src.detect_bursts import burst_flux
    x = make_tone(SR, 200.0, t_start=0.5)   # below fc0 -> fully unweighted
    times, flux = burst_flux(x, SR)
    # steady state: the 200 Hz tone is 0.9977 periods per 220-sample window, so its
    # near-DC leakage phase-couples into weighted bins and oscillates ~1e-2 - still
    # ~1/5000 of a burst's flux. Any weight error would push this to O(1).
    steady = flux[(times > 0.55) & (times < 2.0)]
    assert steady.max() < 0.05, steady.max()
    # onset partial-window artifact stays small vs an in-band burst
    _, flux_hi = burst_flux(make_tone(SR, 2000.0, t_start=0.5), SR)
    assert flux.max() < 0.1 * flux_hi.max(), (flux.max(), flux_hi.max())


def make_band_noise(sr, t0, dur, lo, hi, amp=0.2, seed=1):
    n = int(dur * sr)
    t = np.arange(n) / sr
    x = amp * np.random.default_rng(seed).normal(0, 1, n)
    # crude band-limit with a scipy butter filter
    from scipy.signal import butter, sosfilt
    nyq = sr / 2
    sos = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
    y = np.zeros(sr * 2)
    i0 = int(t0 * sr)
    y[i0:i0 + n] = sosfilt(sos, x) * np.hanning(n)
    return y


def test_weak_labial_burst_detected():
    from src.detect_bursts import detect_bursts
    x = make_band_noise(SR, 1.2, 0.025, 200, 3000, amp=0.2)
    b = detect_bursts(x, SR)
    assert len(b) == 1, b
    assert abs(b[0].onset_s - 1.2) <= 0.008, b[0].onset_s


def test_vowel_onset_ramp_not_detected():
    from src.detect_bursts import detect_bursts
    # silence, then a 200 ms rising formant-like sweep (broad, slow -> vetoed)
    dur = 2.0
    t = np.arange(int(SR * dur)) / SR
    x = np.zeros_like(t)
    m = t >= 0.5
    f = 300 + (700 - 300) * (t[m] - 0.5) / 0.2
    env = np.clip((t[m] - 0.5) / 0.2, 0, 1)
    x[m] = 0.4 * env * np.sin(2 * np.pi * np.cumsum(f) / SR)
    assert detect_bursts(x, SR) == []


def test_two_pulses_both_detected():
    from src.detect_bursts import detect_bursts
    x = np.zeros(SR * 2)
    make_pulse(x, 1.000, dur=0.030, seed=0)
    make_pulse(x, 1.500, dur=0.020, seed=2)
    b = detect_bursts(x, SR)
    assert len(b) == 2, b
    assert b[0].onset_s < b[1].onset_s
    assert abs(b[0].onset_s - 1.0) <= 0.005 and abs(b[1].onset_s - 1.5) <= 0.005


def test_confidence_ordering():
    from src.detect_bursts import detect_bursts
    x = np.zeros(SR * 2)
    make_pulse(x, 1.000, dur=0.030, amp=0.5, seed=0)   # strong
    make_pulse(x, 1.500, dur=0.030, amp=0.15, seed=2)  # weak
    b = detect_bursts(x, SR)
    assert len(b) == 2, b
    assert b[0].confidence > b[1].confidence, (b[0].confidence, b[1].confidence)


def make_gt_grid(path, dur=2.0):
    import textgrids
    from src.textgrid import _interval_tier
    g = textgrids.TextGrid()
    g["word"] = _interval_tier(dur, [(0.9, 1.4, "kari")])
    g["consonant"] = _interval_tier(dur, [(0.95, 1.04, "k1")])
    g["vowel"] = _interval_tier(dur, [(1.04, 1.30, "k_a1")])
    g["burst"] = _interval_tier(dur, [(1.000, 1.006, "k1_br")])
    g["VOT"] = _interval_tier(dur, [])
    from src.textgrid import write_grid
    write_grid(g, path)
    return g


def test_cli_writes_csv_and_proposed_grid(tmp_path):
    from src.detect_bursts import main
    wav = str(tmp_path / "w.WAV")
    import soundfile as sf
    x = np.zeros(SR * 2); make_pulse(x, 1.000, dur=0.030, seed=0)
    sf.write(wav, x, SR)
    make_gt_grid(str(tmp_path / "w.TextGrid"))
    rc = main([wav, "--out", str(tmp_path / "out")])
    assert rc == 0
    csv_p = tmp_path / "out" / "w_bursts.csv"
    grid_p = tmp_path / "out" / "w_proposed.TextGrid"
    assert csv_p.exists() and grid_p.exists()
    import csv as _csv
    with open(csv_p) as f:
        rows = list(_csv.DictReader(f))
    assert len(rows) >= 1
    assert abs(float(rows[0]["t_onset_s"]) - 1.0) <= 0.005
    from src.textgrid import read_grid
    g = read_grid(str(grid_p))
    assert "burst" in g and "burst_auto" in g
    gt = [iv for iv in g["burst"] if str(iv.text).strip()]
    assert len(gt) == 1 and gt[0].xmin == 1.000   # GT tier untouched
    auto = [iv for iv in g["burst_auto"] if str(iv.text).strip()]
    assert len(auto) == 1
    assert str(auto[0].text) == "k1_br"
    assert abs(auto[0].xmin - 1.0) <= 0.008


def test_cli_no_grid_csv_only(tmp_path):
    from src.detect_bursts import main
    import soundfile as sf
    wav = str(tmp_path / "n.WAV")
    x = np.zeros(SR * 2); make_pulse(x, 1.0, dur=0.030, seed=0)
    sf.write(wav, x, SR)
    rc = main([wav, "--out", str(tmp_path / "out")])
    assert rc == 0
    assert (tmp_path / "out" / "n_bursts.csv").exists()
    assert not (tmp_path / "out" / "n_proposed.TextGrid").exists()


def test_cli_no_grid_flag(tmp_path):
    from src.detect_bursts import main
    import soundfile as sf
    wav = str(tmp_path / "g.WAV")
    x = np.zeros(SR * 2); make_pulse(x, 1.0, dur=0.030, seed=0)
    sf.write(wav, x, SR)
    make_gt_grid(str(tmp_path / "g.TextGrid"))
    rc = main([wav, "--out", str(tmp_path / "out"), "--no-grid"])
    assert rc == 0
    assert not (tmp_path / "out" / "g_proposed.TextGrid").exists()


def test_load_audio_stereo(tmp_path):
    from src.detect_bursts import load_audio, detect_bursts
    import soundfile as sf
    x = np.zeros(SR * 2); make_pulse(x, 1.0, dur=0.030, seed=0)
    stereo = np.stack([x, x * 0.5], axis=1)
    sf.write(str(tmp_path / "s.WAV"), stereo, SR)
    a, sr = load_audio(str(tmp_path / "s.WAV"))
    assert a.ndim == 1 and sr == SR
    b = detect_bursts(a, sr)
    assert len(b) == 1 and abs(b[0].onset_s - 1.0) <= 0.005


def test_pulses_at_file_edges():
    from src.detect_bursts import detect_bursts
    x = np.zeros(SR * 2)
    make_pulse(x, 0.005, dur=0.030, seed=0)
    make_pulse(x, 1.965, dur=0.030, seed=3)
    b = detect_bursts(x, SR)
    assert len(b) == 2, b
    assert b[0].onset_s <= 0.012 and b[1].offset_s >= 1.990


def test_two_peaks_one_region_merge_to_one_candidate():
    from src.detect_bursts import detect_bursts
    from scipy.signal import butter, sosfilt
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    sos = butter(4, [500 / (SR / 2), 1500 / (SR / 2)], btype="band", output="sos")
    sig = sosfilt(sos, np.random.default_rng(7).normal(0, 1, n))
    env = np.ones(n)
    d0, d1 = n // 2 - 101, n // 2 + 101   # 2-hop dip: one continuous region
    env[d0:d1] = 0.15
    x = np.zeros(SR * 2)
    i0 = int(1.0 * SR)
    x[i0:i0 + n] = 0.5 * sig * env * np.hanning(n)
    b = detect_bursts(x, SR, min_gap_s=0.02)
    assert len(b) == 1, b
    assert all(c.duration_ms >= 0 for c in b)


def test_candidates_boxes_never_overlap():
    from src.detect_bursts import detect_bursts
    x = np.zeros(SR * 2)
    make_pulse(x, 0.500, dur=0.015, seed=1)
    make_pulse(x, 1.000, dur=0.030, seed=0)
    make_pulse(x, 1.500, dur=0.015, seed=2)
    b = detect_bursts(x, SR)
    boxes = sorted((c.onset_s, max(c.offset_s, c.onset_s + 0.005)) for c in b)
    for i in range(len(boxes) - 1):
        assert boxes[i + 1][0] > boxes[i][0], boxes
        assert boxes[i][1] <= boxes[i + 1][0] + 1e-9, boxes


def test_proposed_grid_span_follows_input_grid(tmp_path):
    from src.detect_bursts import main
    import soundfile as sf
    wav = str(tmp_path / "s.WAV")
    x = np.zeros(SR * 2); make_pulse(x, 1.0, dur=0.030, seed=0)
    sf.write(wav, x, SR)
    make_gt_grid(str(tmp_path / "s.TextGrid"), dur=1.5)   # grid shorter than audio
    rc = main([wav, "--out", str(tmp_path / "out")])
    assert rc == 0
    from src.textgrid import read_grid
    g = read_grid(str(tmp_path / "out" / "s_proposed.TextGrid"))
    spans = [(t[0].xmin, t[-1].xmax) for t in g.values()]
    assert len(set(spans)) == 1, spans
    assert abs(spans[0][1] - 1.5) < 1e-6, spans


def test_proposed_grid_name_unique_when_both_tiers_exist(tmp_path):
    from src.detect_bursts import main
    import soundfile as sf
    import textgrids
    from src.textgrid import read_grid, write_grid, _interval_tier
    wav = str(tmp_path / "c.WAV")
    x = np.zeros(SR * 2); make_pulse(x, 1.0, dur=0.030, seed=0)
    sf.write(wav, x, SR)
    g = textgrids.TextGrid()
    g["word"] = _interval_tier(2.0, [(0.9, 1.4, "kari")])
    g["consonant"] = _interval_tier(2.0, [(0.95, 1.04, "k1")])
    g["burst"] = _interval_tier(2.0, [(1.000, 1.006, "k1_br")])
    g["burst_auto"] = _interval_tier(2.0, [(1.010, 1.020, "old")])
    g["VOT"] = _interval_tier(2.0, [])
    write_grid(g, str(tmp_path / "c.TextGrid"))
    rc = main([wav, "--out", str(tmp_path / "out")])
    assert rc == 0
    out = read_grid(str(tmp_path / "out" / "c_proposed.TextGrid"))
    assert [iv for iv in out["burst"] if str(iv.text).strip()][0].text == "k1_br"
    assert [iv for iv in out["burst_auto"] if str(iv.text).strip()][0].text == "old"
    new_names = [n for n in out
                 if n not in ("word", "consonant", "burst", "burst_auto", "VOT")]
    assert len(new_names) == 1, list(out)


def test_cli_rejects_bad_inputs(tmp_path):
    from src.detect_bursts import main
    import soundfile as sf
    wav = str(tmp_path / "i.WAV")
    sf.write(wav, np.zeros(SR), SR)
    with pytest.raises(SystemExit):
        main(["/nonexistent/file.wav", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        main([wav, "--out", str(tmp_path / "out"), "--fc0", "2000", "--fc1", "1000"])
