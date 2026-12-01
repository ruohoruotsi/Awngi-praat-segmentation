"""Pilot: stock-default detector vs M.'s burst tiers. Report first, tune later."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

F_1011 = ("audio/initial stops/1011_spf3_word-initial_24", "word")
F_1114 = ("audio/intervocalic stops/1114_spm32_intervocalic-19", "word")
UNANNOTATED = ("audio/1202_spm37_word-initial", None)
F_1203 = ("audio/1203_spm37_intervocalic", None)

def gt_bursts(rel_path, tier="burst"):
    from src.textgrid import read_grid
    g = read_grid(os.path.join(REPO, rel_path + ".TextGrid"))
    return [(iv.xmin, iv.xmax, str(iv.text).strip())
            for iv in g[tier] if str(iv.text).strip()]

def annotated_span(rel_path, margin=1.0):
    from src.textgrid import read_grid
    g = read_grid(os.path.join(REPO, rel_path + ".TextGrid"))
    words = [iv for iv in g["word"] if str(iv.text).strip()]
    return (words[0].xmin - margin, words[-1].xmax + margin)

def match(cands, gts, tol_s=0.010):
    """Greedy 1:1 by nearest onset. TP iff onset in [gt.xmin-tol, gt.xmax+tol]."""
    hits, misses = [], []
    used = set()
    for c in sorted(cands, key=lambda c: c.onset_s):
        best = None
        for j, (a, b, lab) in enumerate(gts):
            if j in used:
                continue
            if a - tol_s <= c.onset_s <= b + tol_s:
                d = min(abs(c.onset_s - a), abs(c.onset_s - b))
                if best is None or d < best[1]:
                    best = (j, d)
        if best:
            used.add(best[0])
            hits.append((c, gts[best[0]]))
    for j, (a, b, lab) in enumerate(gts):
        if j not in used:
            misses.append((lab, a, b))
    return hits, misses

def pilot_report(name, hits, misses, cands, gts, span):
    import numpy as np
    in_span = [c for c in cands if span[0] <= c.onset_s <= span[1]]
    fas = [c for c in in_span
           if all(c.onset_s < a - 0.05 or c.onset_s > b + 0.05 for a, b, _ in gts)]
    onset_err = [(c.onset_s - min(a, b)) * 1000 for c, (a, b, _) in hits]
    offset_err = [(c.offset_s - max(a, b)) * 1000 for c, (a, b, _) in hits]
    def ms(v):
        v = np.array(v)
        return f"mean={v.mean():+.1f} median={np.median(v):+.1f} max|.|={np.abs(v).max():.1f}" if len(v) else "n/a"
    print(f"--- pilot: {name}")
    print(f"  GT boxes: {len(gts)}   candidates: {len(in_span)} in span / {len(cands)} whole file")
    print(f"  hits: {len(hits)}/{len(gts)} ({100*len(hits)/max(1,len(gts)):.0f}%)")
    print(f"  onset err (ms, vs box start): {ms(onset_err)}")
    print(f"  offset err (ms, vs box end):  {ms(offset_err)}")
    print(f"  false alarms in span: {len(fas)}" + (f" -> {[round(c.onset_s,3) for c in fas][:10]}" if fas else ""))
    print(f"  missed GT: {[lab for _, _, lab in misses] or 'none'}")


def test_pilot_1011_word_initial():
    from src.detect_bursts import detect_bursts, load_audio
    rel = F_1011[0]
    x, sr = load_audio(os.path.join(REPO, rel + ".WAV"))
    gts = gt_bursts(rel)
    span = annotated_span(rel)
    cands = detect_bursts(x, sr)
    hits, misses = match([c for c in cands if span[0] <= c.onset_s <= span[1]], gts)
    pilot_report("1011 word-initial", hits, misses, cands, gts, span)
    assert len(gts) == 30
    assert len(hits) >= 27, f"hit rate {len(hits)}/{len(gts)} below 90% floor"

def test_pilot_1114_intervocalic_report_only():
    from src.detect_bursts import detect_bursts, load_audio
    rel = F_1114[0]
    x, sr = load_audio(os.path.join(REPO, rel + ".WAV"))
    gts = gt_bursts(rel)
    span = annotated_span(rel)
    cands = [c for c in detect_bursts(x, sr) if span[0] <= c.onset_s <= span[1]]
    hits, misses = match(cands, gts)
    pilot_report("1114 intervocalic (report-only)", hits, misses, cands, gts, span)

def test_pilot_unannotated_layouts_run():
    from src.detect_bursts import detect_bursts, load_audio
    for rel, _ in (UNANNOTATED, F_1203):
        x, sr = load_audio(os.path.join(REPO, rel + ".WAV"))
        cands = detect_bursts(x, sr)
        print(f"{os.path.basename(rel)}: {len(cands)} candidates (whole file)")
        assert isinstance(cands, list)
