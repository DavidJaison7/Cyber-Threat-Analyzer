"""
evaluate.py — V4 Cyber Threat Detection Evaluation Pipeline
=============================================================
Compares model analysis JSONs vs human annotation JSONs.
Produces per-class and overall metrics ready for paper tables.

Folder structure expected:
    CYBER_THREAT_ANALYZER_V4/
        analysis/       <- model output JSONs  (analysis_xxxx_VideoNN_*.json)
        Annotation/     <- human annotation JSONs (VideoNN_*_annotation.json)

Usage:
    python evaluate.py
    python evaluate.py --analysis analysis/ --annotation Annotation/
    python evaluate.py --analysis analysis/video01.json --annotation Annotation/video01_annotation.json
    python evaluate.py --output results/
"""

import os, sys, re, json, argparse, glob
from collections import defaultdict

# ──────────────────────────────────────────────
# CATEGORIES — must match ThreatCategory enum
# ──────────────────────────────────────────────
CATEGORIES = [
    "malware",
    "network_attack",
    "phishing",
    "data_theft",
    "social_engineering",
]
SAFE_LABEL = "safe"
ALL_LABELS = [SAFE_LABEL] + CATEGORIES   # 6 total (safe + 5 threat classes)
FRAME_STEP = 1.0                          # evaluate every 1 second


# ══════════════════════════════════════════════
# 1. LOADERS
# ══════════════════════════════════════════════

def load_annotation(path):
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return [_parse_annotation(d) for d in data]
    return _parse_annotation(data)


def _parse_annotation(data):
    threat_segs = {}
    for ann in data.get("annotations", []):
        cat  = ann["threat_type"]
        segs = [(float(s["start"]), float(s["end"])) for s in ann.get("segments", [])]
        if segs:
            threat_segs[cat] = segs
    safe_segs = [(float(s["start"]), float(s["end"])) for s in data.get("safe_segments", [])]
    return {
        "video":           data.get("video", "unknown"),
        "duration_s":      float(data.get("duration_s") or 0.0),
        "threat_segments": threat_segs,
        "safe_segments":   safe_segs,
    }


# Maps for category inference when OCR pattern matcher doesn't fire
SCENE_TO_CAT = {
    "hacking_terminal":   "network_attack",
    "network_scanner":    "network_attack",
    "hacking_os_desktop": "network_attack",
    "dark_web":           "network_attack",
    "phishing_page":      "phishing",
    "ransomware_screen":  "malware",
    "code_editor":        "malware",
    "login_page":         "phishing",
}
BEHAVIOR_TO_CAT = {
    "attack_running":        "network_attack",
    "exploit_launched":      "network_attack",   # FIX: too generic alone; exploit only via OCR
    "wordlist_loaded":       "network_attack",
    "failed_authentication": "network_attack",
    "phishing_setup":        "phishing",
    "data_exfiltration":     "data_theft",
    "credentials_visible":   "data_theft",
    "privilege_escalation":  "network_attack",   # FIX: privilege_escalation alone → network_attack
    "code_editing":          "malware",
    "tool_loaded":           "network_attack",
    "target_entered":        "network_attack",
}

# Threat TYPES that must override category majority vote (specific beats generic)
# e.g. tech_support_scam fires alongside phishing patterns — social_eng must win
# e.g. metasploit_pattern is the ONLY reliable signal for exploit category
PRIORITY_THREAT_TYPES = {
    "tech_support_scam":    "social_engineering",
    "metasploit_pattern":   "exploit",
    "keyboard_hook":        "malware",   # pynput/on_press → always malware
    "keylogger_import":     "malware",
    "ransomware_encryption_notice": "malware",
    "bitcoin_ransom_demand":        "malware",
    "encryption_extension":         "malware",
    "decryption_key_offer":         "malware",
    "tor/darkweb_payment":          "malware",
    "credential_dump":      "data_theft",
}


def load_model_output(path):
    with open(path) as f:
        data = json.load(f)
    meta       = data["report_metadata"]
    video_name = os.path.basename(meta.get("video_file", ""))
    duration   = float(meta.get("video_duration", "0").replace("s", ""))

    frames = []
    for frame in data.get("timeline", []):
        ts    = float(frame["timestamp"])
        fa    = frame.get("fused_assessment", {})
        score = float(fa.get("fused_threat_score", 0.0))
        safe  = frame.get("is_safe", True)

        cats = set()

        # Step 1a: Priority threat TYPES — these override majority vote
        # (e.g. tech_support_scam fires alongside phishing but must win;
        #  metasploit_pattern is the only reliable signal for exploit)
        priority_cat = None
        for t in frame.get("threats", []):
            if t.get("severity", "info").lower() != "info":
                ttype = t.get("type", "")
                if ttype in PRIORITY_THREAT_TYPES:
                    priority_cat = PRIORITY_THREAT_TYPES[ttype]
                    break  # first priority type wins

        if priority_cat:
            cats.add(priority_cat)

        # Step 1b: OCR pattern matches — MAJORITY VOTE on category
        # (only runs if no priority type was found)
        from collections import Counter
        cat_counts = Counter()
        for t in frame.get("threats", []):
            if t.get("severity", "info").lower() != "info":
                cat = t.get("category", "")
                if cat:
                    cat_counts[cat] += 1

        # Pick the single most-voted category (majority wins, not random set order)
        if not cats and cat_counts:
            top_cat = cat_counts.most_common(1)[0][0]
            cats.add(top_cat)

        # Step 2: Visual scene inference (when OCR missed)
        if not safe and not cats:
            scene    = frame.get("visual_classification", {}).get("scene_type", "")
            vis_conf = frame.get("visual_classification", {}).get("confidence", 0.0)
            if vis_conf >= 0.3 and scene in SCENE_TO_CAT:
                cats.add(SCENE_TO_CAT[scene])

        # Step 3: Behavioral action inference (when OCR + visual both missed)
        if not safe and not cats:
            for action in (frame.get("behavioral_actions") or []):
                atype = action.get("action_type", "")
                aconf = action.get("confidence", 0.0)
                if aconf >= 0.6 and atype in BEHAVIOR_TO_CAT:
                    cats.add(BEHAVIOR_TO_CAT[atype])

        # Step 4: Final fallback — fused says threat but no category resolved yet
        if not safe and not cats and score >= 0.4:
            beh = fa.get("behavioral_score", 0.0)
            vis = fa.get("visual_score", 0.0)
            ocr = fa.get("ocr_score",   0.0)
            if ocr >= beh and ocr >= vis:
                cats.add("malware")        # OCR dominant → code/malware
            elif vis >= beh:
                cats.add("phishing")       # Visual dominant → phishing page
            else:
                cats.add("network_attack") # Behavioral dominant → network threat

        # A frame is safe only if model explicitly says so AND score is low
        # Raising sensitivity: score >= 0.45 with is_safe=False → treat as threat
        if (safe and score < 0.45) or (not safe and not cats):
            cats = {SAFE_LABEL}
        elif safe and score >= 0.45 and not cats:
            # Borderline frame — model says safe but score is medium
            # Run inference chain to see if any category can be resolved
            scene    = frame.get("visual_classification", {}).get("scene_type", "")
            vis_conf = frame.get("visual_classification", {}).get("confidence", 0.0)
            if vis_conf >= 0.35 and scene in SCENE_TO_CAT:
                cats.add(SCENE_TO_CAT[scene])
            else:
                cats = {SAFE_LABEL}

        frames.append({
            "timestamp":            ts,
            "predicted_categories": list(cats),
            "fused_score":          score,
            "is_safe":              safe,
        })

    return {"video": video_name, "duration_s": duration, "frames": frames}


# ══════════════════════════════════════════════
# 2. TIMELINE BUILDERS
# ══════════════════════════════════════════════

def annotation_to_timeline(ann):
    duration = ann["duration_s"]
    if duration == 0:
        ends = [s[1] for segs in ann["threat_segments"].values() for s in segs]
        ends += [s[1] for s in ann["safe_segments"]]
        duration = max(ends) if ends else 60.0

    timeline = {}
    t = FRAME_STEP
    while t <= duration + FRAME_STEP:
        key = round(t, 1)
        labels = set()
        for cat, segs in ann["threat_segments"].items():
            for start, end in segs:
                if start <= t <= end:
                    labels.add(cat)
        for start, end in ann["safe_segments"]:
            if start <= t <= end:
                labels.add(SAFE_LABEL)
        timeline[key] = labels if labels else {SAFE_LABEL}
        t += FRAME_STEP
    return timeline


def model_to_timeline(model):
    timeline = {}
    for frame in model["frames"]:
        t = round(float(frame["timestamp"]), 1)
        timeline[t] = set(frame["predicted_categories"])
    return timeline


# ══════════════════════════════════════════════
# 3. FILE MATCHING
# ══════════════════════════════════════════════

def extract_key(filename):
    name = os.path.basename(filename).lower()
    name = re.sub(r'^analysis_[a-f0-9]{8}_', '', name)  # strip old hash prefix
    name = re.sub(r'_\d{8}_\d{6}', '', name)            # strip timestamp
    name = name.replace("_annotation", "")               # strip _annotation
    name = name.replace("_analysis", "")                 # strip _analysis
    name = name.replace(".json", "").replace(".mp4", "")
    return name


def match_files(analysis_dir, annotation_dir):
    model_files = glob.glob(os.path.join(analysis_dir, "*.json"))
    annot_files = glob.glob(os.path.join(annotation_dir, "*.json"))

    model_idx = {extract_key(f): f for f in model_files}
    annot_idx = {extract_key(f): f for f in annot_files}

    matched = sorted(set(model_idx) & set(annot_idx))
    unmatched_m = set(model_idx) - set(matched)
    unmatched_a = set(annot_idx) - set(matched)

    if unmatched_m:
        print(f"\n  ⚠ Model files with no annotation  : {sorted(unmatched_m)}")
    if unmatched_a:
        print(f"  ⚠ Annotations with no model output: {sorted(unmatched_a)}")

    return [(model_idx[k], annot_idx[k], k) for k in matched]


# ══════════════════════════════════════════════
# 4. METRICS
# ══════════════════════════════════════════════

class Metrics:
    def __init__(self):
        self.tp  = defaultdict(int)
        self.fp  = defaultdict(int)
        self.fn  = defaultdict(int)
        self.tn  = defaultdict(int)
        self.total_frames = 0
        self.per_video    = []

    def add(self, gt, pred):
        self.total_frames += 1
        for label in ALL_LABELS:
            g = label in gt
            p = label in pred
            if   g and p:     self.tp[label] += 1
            elif not g and p: self.fp[label] += 1
            elif g and not p: self.fn[label] += 1
            else:             self.tn[label] += 1

    def precision(self, l):
        d = self.tp[l] + self.fp[l]; return self.tp[l]/d if d else 0.0
    def recall(self, l):
        d = self.tp[l] + self.fn[l]; return self.tp[l]/d if d else 0.0
    def f1(self, l):
        p,r = self.precision(l), self.recall(l)
        return 2*p*r/(p+r) if (p+r) else 0.0
    def specificity(self, l):
        d = self.tn[l] + self.fp[l]; return self.tn[l]/d if d else 0.0
    def accuracy(self, l):
        d = self.tp[l]+self.tn[l]+self.fp[l]+self.fn[l]
        return (self.tp[l]+self.tn[l])/d if d else 0.0

    def macro(self, fn):
        vals = [fn(l) for l in CATEGORIES if (self.tp[l]+self.fn[l]) > 0]
        return sum(vals)/len(vals) if vals else 0.0

    def overall_accuracy(self):
        # Frame-level accuracy: correct_frames / total_frames
        # A frame is correct if at least one predicted label matches ground truth
        # This is tracked separately via per_video correct counts
        correct = sum(v["correct"] for v in self.per_video)
        total   = sum(v["frames"]  for v in self.per_video)
        return correct / total if total else 0.0


# ══════════════════════════════════════════════
# 5. REPORT PRINTING
# ══════════════════════════════════════════════

def print_report(m, pairs):
    W = 82
    print(f"\n{'═'*W}")
    print("  V4 CYBER THREAT DETECTION — EVALUATION REPORT")
    print(f"{'═'*W}")
    print(f"  Videos evaluated : {len(pairs)}")
    print(f"  Total frames     : {m.total_frames}")
    print(f"{'═'*W}")

    # Per-class table
    print(f"\n  {'CLASS':<20} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>6} │ "
          f"{'Prec':>7} {'Rec':>7} {'F1':>7} {'Spec':>7} {'Acc':>7}")
    print("  " + "─"*78)
    for label in ALL_LABELS:
        mark = "  " if label == SAFE_LABEL else "  "
        print(f"{mark}{label:<20} {m.tp[label]:>5} {m.fp[label]:>5} {m.fn[label]:>5} "
              f"{m.tn[label]:>6} │ "
              f"{m.precision(label):>7.1%} {m.recall(label):>7.1%} "
              f"{m.f1(label):>7.1%} {m.specificity(label):>7.1%} "
              f"{m.accuracy(label):>7.1%}")
    print("  " + "─"*78)

    mp = m.macro(m.precision)
    mr = m.macro(m.recall)
    mf = m.macro(m.f1)
    ms = m.macro(m.specificity)
    oa = m.overall_accuracy()

    print("  " + "-"*78)
    print("  Macro avg over threat classes only (safe excluded, zero-support classes skipped)")
    print(f"  {'MACRO AVG':<20} {'':>5} {'':>5} {'':>5} {'':>6} │ "
          f"{mp:>7.1%} {mr:>7.1%} {mf:>7.1%} {ms:>7.1%} {oa:>7.1%}")

    print(f"\n{'═'*W}")
    print("  PAPER TABLE VALUES  — copy into Table III / IV")
    print(f"{'═'*W}")
    print(f"  Accuracy         :  {oa:.2%}   ({oa*100:.2f}%)")
    print(f"  Precision        :  {mp:.2%}   ({mp*100:.2f}%)")
    print(f"  Recall           :  {mr:.2%}   ({mr*100:.2f}%)")
    print(f"  F1-Score         :  {mf:.2%}   ({mf*100:.2f}%)")
    print(f"  Specificity      :  {ms:.2%}   ({ms*100:.2f}%)")
    print(f"{'═'*W}")

    print(f"\n  PER-VIDEO BREAKDOWN:")
    print(f"  {'Video':<45} {'Frames':>7} {'Correct':>8} {'Acc':>8}")
    print("  " + "─"*72)
    for v in m.per_video:
        print(f"  {v['video']:<45} {v['frames']:>7} {v['correct']:>8} {v['accuracy']:>8.1%}")
    print()


# ══════════════════════════════════════════════
# 6. SAVE JSON REPORT
# ══════════════════════════════════════════════

def save_report(m, pairs, out_path):
    report = {
        "summary": {
            "videos_evaluated":  len(pairs),
            "total_frames":      m.total_frames,
            "overall_accuracy":  round(m.overall_accuracy(), 4),
            "macro_precision":   round(m.macro(m.precision), 4),
            "macro_recall":      round(m.macro(m.recall), 4),
            "macro_f1":          round(m.macro(m.f1), 4),
            "macro_specificity": round(m.macro(m.specificity), 4),
        },
        "per_class": {
            label: {
                "tp":          m.tp[label],
                "fp":          m.fp[label],
                "fn":          m.fn[label],
                "tn":          m.tn[label],
                "precision":   round(m.precision(label), 4),
                "recall":      round(m.recall(label), 4),
                "f1":          round(m.f1(label), 4),
                "specificity": round(m.specificity(label), 4),
                "accuracy":    round(m.accuracy(label), 4),
            } for label in ALL_LABELS
        },
        "per_video": m.per_video,
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  ✅ Metrics JSON  → {out_path}")
    return report


# ══════════════════════════════════════════════
# 7. PLOTS
# ══════════════════════════════════════════════

def save_plots(m, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  ⚠  matplotlib not installed — skipping plots.")
        print("     pip install matplotlib")
        return

    labels = ALL_LABELS
    prec   = [m.precision(l)*100 for l in labels]
    rec    = [m.recall(l)*100    for l in labels]
    f1v    = [m.f1(l)*100        for l in labels]
    spec   = [m.specificity(l)*100 for l in labels]
    x      = np.arange(len(labels))
    w      = 0.2

    # ── 1. Grouped bar: Precision / Recall / F1 / Specificity ──
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x-1.5*w, prec, w, label="Precision",   color="#3b82f6", alpha=0.9)
    ax.bar(x-0.5*w, rec,  w, label="Recall",      color="#f59e0b", alpha=0.9)
    ax.bar(x+0.5*w, f1v,  w, label="F1-Score",    color="#10b981", alpha=0.9)
    ax.bar(x+1.5*w, spec, w, label="Specificity", color="#8b5cf6", alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 115); ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Per-Class Metrics — V4 Cyber Threat Detection", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9); plt.tight_layout()
    p = os.path.join(out_dir, "per_class_metrics.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✅ Per-class metrics → {p}")

    # ── 2. F1 bar chart ──
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#22c55e" if l == SAFE_LABEL else "#3b82f6" for l in labels]
    bars = ax.bar(labels, f1v, color=colors, edgecolor="white")
    mf = m.macro(m.f1)*100
    ax.axhline(mf, color="red", linestyle="--", linewidth=1.2, label=f"Macro F1 = {mf:.1f}%")
    for bar, v in zip(bars, f1v):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
                f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_ylim(0, 115); ax.set_ylabel("F1-Score (%)", fontsize=11)
    ax.set_title("Per-Class F1-Score — V4 System", fontsize=13, fontweight="bold")
    ax.legend(); plt.xticks(rotation=30, ha="right", fontsize=9); plt.tight_layout()
    p2 = os.path.join(out_dir, "per_class_f1.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✅ F1 bar chart      → {p2}")

    # ── 3. TP / FP / FN stacked bar ──
    tp_v = [m.tp[l] for l in labels]
    fp_v = [m.fp[l] for l in labels]
    fn_v = [m.fn[l] for l in labels]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, tp_v, label="TP (Correct)", color="#10b981")
    ax.bar(labels, fp_v, bottom=tp_v, label="FP (False Alarm)", color="#f59e0b")
    ax.bar(labels, fn_v, bottom=[a+b for a,b in zip(tp_v,fp_v)], label="FN (Missed)", color="#ef4444")
    ax.set_ylabel("Frame Count", fontsize=11)
    ax.set_title("TP / FP / FN per Class — V4 System", fontsize=13, fontweight="bold")
    ax.legend(); plt.xticks(rotation=30, ha="right", fontsize=9); plt.tight_layout()
    p3 = os.path.join(out_dir, "tp_fp_fn.png")
    plt.savefig(p3, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✅ TP/FP/FN chart    → {p3}")

    # ── 4. Radar chart (overall) ──
    try:
        from matplotlib.patches import FancyArrowPatch
        categories_plot = CATEGORIES
        N = len(categories_plot)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        f1_radar = [m.f1(l) for l in categories_plot] + [m.f1(categories_plot[0])]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
        ax.plot(angles, f1_radar, "o-", linewidth=2, color="#3b82f6")
        ax.fill(angles, f1_radar, alpha=0.25, color="#3b82f6")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories_plot, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title("Per-Class F1-Score Radar — V4 System",
                     fontsize=12, fontweight="bold", pad=20)
        plt.tight_layout()
        p4 = os.path.join(out_dir, "radar_f1.png")
        plt.savefig(p4, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  ✅ Radar chart       → {p4}")
    except Exception:
        pass


# ══════════════════════════════════════════════
# 8. MAIN
# ══════════════════════════════════════════════

def evaluate_pair(model_path, annot_path, m):
    model = load_model_output(model_path)
    annot = load_annotation(annot_path)

    # Handle list from Export All
    if isinstance(annot, list):
        key   = extract_key(model["video"])
        annot = next((a for a in annot if extract_key(a["video"]) == key), None)
        if not annot:
            print(f"  ⚠ No annotation match for {model['video']}")
            return

    if annot["duration_s"] == 0.0:
        annot["duration_s"] = model["duration_s"]

    # ── KEY FIX: only evaluate at timestamps the model actually sampled ──
    # Evaluating every second would penalise the model for frames it never
    # processed, creating fake FNs at all unsampled seconds.
    pred_tl  = model_to_timeline(model)
    model_ts = sorted(pred_tl.keys())

    def gt_label_at(ts):
        """Ground-truth label at a given timestamp — checks segments directly."""
        labels = set()
        for cat, segs in annot["threat_segments"].items():
            for start, end in segs:
                if start <= ts <= end:
                    labels.add(cat)
        for start, end in annot["safe_segments"]:
            if start <= ts <= end:
                labels.add(SAFE_LABEL)
        return labels if labels else {SAFE_LABEL}

    correct = 0
    for ts in model_ts:
        gt   = gt_label_at(ts)
        pred = pred_tl[ts]
        m.add(gt, pred)
        if gt & pred:
            correct += 1

    total = len(model_ts)
    acc   = correct / total if total else 0.0
    m.per_video.append({"video": model["video"], "frames": total,
                         "correct": correct, "accuracy": round(acc, 4)})
    print(f"  ✓  {model['video']:<45} {total:>4} frames   acc={acc:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis",   default="analysis",   help="Model output folder or JSON")
    parser.add_argument("--annotation", default="Annotation", help="Annotation folder or JSON")
    parser.add_argument("--output",     default=".",          help="Output folder for results")
    args = parser.parse_args()

    print("\n" + "═"*60)
    print("  V4 CYBER THREAT — EVALUATION PIPELINE")
    print("═"*60)

    os.makedirs(args.output, exist_ok=True)

    if args.analysis.endswith(".json") and args.annotation.endswith(".json"):
        pairs = [(args.analysis, args.annotation, extract_key(args.analysis))]
    else:
        pairs = match_files(args.analysis, args.annotation)

    if not pairs:
        print("\n  ❌ No matched pairs found.")
        print(f"     Model files    : {args.analysis}")
        print(f"     Annotation files: {args.annotation}")
        print("\n  Naming example:")
        print("     analysis/analysis_xxxx_Video02_CyberThreats_20260309.json")
        print("     Annotation/Video02_CyberThreats_annotation.json")
        sys.exit(1)

    print(f"\n  Found {len(pairs)} matched pair(s):\n")

    m = Metrics()
    for model_path, annot_path, key in pairs:
        evaluate_pair(model_path, annot_path, m)

    print_report(m, pairs)
    save_report(m, pairs, os.path.join(args.output, "metrics_report.json"))
    save_plots(m, args.output)

    print(f"\n  All outputs → {os.path.abspath(args.output)}\n")


if __name__ == "__main__":
    main()
