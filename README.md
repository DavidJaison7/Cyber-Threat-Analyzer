<div align="center">

# 🛡️ Cyber Threat Analyzer

### *Watch any screen recording. Catch cyber threats FRAME BY FRAME. Generate forensic reports automatically.*

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CLIP%20%2B%20Transformers-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20Dashboard-000000?style=for-the-badge&logo=flask&logoColor=white)
![MITRE](https://img.shields.io/badge/MITRE%20ATT%26CK-Mapped-red?style=for-the-badge)

**OCR + CLIP Zero-Shot Vision + Behavioral Sequence Tracking + Multi-Modal Fusion + Forensic NLP Captions**

</div>

---

## 👀 Yo, What Is This ACTUALLY About?

Most security tools only read log files or network packets — they have ZERO clue what's literally happening **on someone's screen**.

So I built **Cyber Threat Analyzer** — a **multi-modal forensic threat detection system** that watches screen recordings (`.mp4`, security demos, insider threat captures, phishing sessions, terminal attacks, whatever) and breaks down **EXACTLY what happened, when it happened, which MITRE ATT&CK technique it matches, and spits out a clean forensic report + web dashboard**.

No massive manual dataset needed to start catching threats. It fuses **4 different brains** together so if one signal misses something, the other modalities catch it AND cross-check each other to keep false alarms low. 🔥

---

## 🧠 Why Multi-Modal? (How It Works Under the Hood)

Instead of relying on just regex or just a heavy CNN, the pipeline stacks four specialized layers:

```text
  🎥 Screen Recording (.mp4)
           │
           ▼
  [1] OptimizedFrameProcessor ──▶ Scene-aware adaptive sampling (skips static dead frames)
           │
           ▼
  [2] UIRegionAnalyzer + ApplicationDetector ──▶ Labels taskbars/toolbars & active apps
           │
           ├──────────────────────────────────┬──────────────────────────────────┐
           ▼                                  ▼                                  ▼
  [3A] EasyOCR + Pattern Engine      [3B] CLIP Visual Classifier        [3C] Behavioral Sequence Analyzer
  • Extracts terminal/browser text   • Zero-shot scene understanding    • Tracks multi-step attacks over time
  • Regex signatures & phishing      • Terminal, phishing page,         • e.g. tool load → target → exploit
  • Maps directly to MITRE ATT&CK      ransomware screen, dark web      • Temporal context across frames
           │                                  │                                  │
           └──────────────────────────────────┼──────────────────────────────────┘
                                              ▼
                                 [4] ThreatFusionEngine
                         • Cross-modal confirmation & risk scoring
                         • Weighs OCR + Visual + Behavioral signals
                                              │
                                              ▼
                                 [5] NLPCaptionGenerator
                    • Forensic / Technical / Legal / Executive reports
                    • Outputs JSON + TXT Captions + Timeline Log + HTML
```

### ✨ Core Highlights
- **🌐 Minimalistic Web App (`web_app.py`)**: Upload a video right in your browser at `http://localhost:5000`, models pre-load ONCE at startup so analyses run fast, with live step-by-step progress & downloadable JSON/HTML reports.
- **👁️ CLIP Zero-Shot Scene Understanding (`clip_visual_classifier.py`)**: Spots hacking terminals, network scanners, ransomware screens, login/phishing pages, and suspicious desktops visually — even when OCR text is blurry or partial.
- **⏱️ Behavioral Sequence Tracking (`behavioral_sequence_analyzer.py`)**: Doesn't just look at single frames in isolation — connects actions across timestamps (`tool_loaded` → `target_entered` → `attack_running` / `data_exfiltration`).
- **🎯 MITRE ATT&CK Mapping (`advanced_threat_detector.py`)**: Maps detected threats straight to MITRE ATT&CK techniques (`T1059`, `T1486`, `T1566`, `T1046`, `T1003`, `T1041`, and more) across Malware, Network Attacks, Phishing, Data Theft, and Social Engineering.
- **📝 4 Forensic Caption Styles (`nlp_caption_generator.py`)**: Switch between `forensic`, `technical`, `legal`, and `executive` report styles (with FLAN-T5 or template-assisted generation).
- **📊 Full Research & Benchmark Suite**: Comes loaded with ground-truth annotations (`Annotation/`), sample test videos (`Dataset/`), frame-level evaluation (`evaluate.py`), LOVO baseline comparisons (`baseline_comparison.py`), modality ablations (`ablation_study.py`), CoOp prompt tuning (`prompt_training_script.py`), and a phishing screenshot benchmark (`phishing_benchmark.py`).

---

## 📊 Real Benchmark Numbers (Not Made Up)

Evaluated on annotated screen-recording videos in this repo (`results/metrics_report.json` & `results/comparison_table.json`):

### Frame-Level Evaluation (`evaluate.py` — 15 Videos / 107 Frames)
| Metric | Score |
| :--- | :---: |
| **Overall Accuracy** | **90.65%** |
| **Macro Precision** | **88.29%** |
| **Macro Recall** | **82.56%** |
| **Macro F1-Score** | **0.8438** |
| **Macro Specificity** | **98.77%** |

### Baseline Comparison (`baseline_comparison.py` — Frame-Level LOVO Cross-Validation)
| Model / Baseline | Accuracy | Precision | Recall | F1-Score | MCC | MTTD (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CLIP ViT-B/32 Zero-shot | 60.71% | 42.00% | 58.33% | 0.4884 | 0.1895 | 2.78s |
| Random Forest + TF-IDF | 63.39% | 39.13% | 25.00% | 0.3051 | 0.0761 | 4.87s |
| Logistic Reg. + TF-IDF | 72.32% | 64.71% | 30.56% | 0.4151 | 0.2949 | 4.72s |
| Regex / Pattern-only | 76.79% | 60.00% | 83.33% | 0.6977 | 0.5357 | 2.39s |
| SVM + TF-IDF | 77.68% | 66.67% | 61.11% | 0.6377 | 0.4778 | 4.64s |
| **🚀 Multi-Modal Fusion (Ours)** | **80.36%** | **67.50%** | **75.00%** | **0.7105** | **0.5643** | **2.57s** |

<p align="center">
  <img src="results/comparison_chart.png" alt="Baseline Comparison Chart" width="49%" />
  <img src="results/comparison_radar.png" alt="Multi-Metric Radar Chart" width="49%" />
</p>

<p align="center">
  <img src="results/per_class_f1.png" alt="Per-Class F1 Scores" width="70%" />
</p>

---

## ⚡ Quick Start (Up & Running in 2 Minutes)

### 1. Clone & Install
```bash
git clone https://github.com/DavidJaison7/Cyber-Threat-Analyzer.git
cd Cyber-Threat-Analyzer

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Web App (Easiest Way) 🌐
```bash
python web_app.py
```
Then open **`http://localhost:5000`** in your browser, drag & drop any screen recording, and watch the multi-modal pipeline break it down live.

### 3. Run via CLI (`main.py`) 💻
```bash
# Full multi-modal forensic analysis
python main.py --video Dataset/Threats/Video01_BruteForce.mp4

# Quick mode (fewer frames, skips LLM captioning for speed)
python main.py --video Dataset/Threats/Video01_BruteForce.mp4 --fast

# Choose output dir & report style (forensic | technical | legal | executive)
python main.py --video Dataset/Threats/Video09_synth_ransomware.mp4 --style legal --output-dir ./my_reports

# Toggle individual modalities on/off for testing
python main.py --video recording.mp4 --no-clip
python main.py --video recording.mp4 --no-behavioral --no-fusion
```

### 4. Run Evaluations & Research Experiments 📈
```bash
# Frame-level evaluation against human ground truth
python evaluate.py

# Compare Multi-Modal system vs SVM, Random Forest, Logistic Regression, Regex & CLIP-only
python baseline_comparison.py

# Modality ablation study (OCR-only vs +CLIP vs +Behavioral)
python ablation_study.py --max-videos 2

# External phishing screenshot benchmark
python phishing_benchmark.py --data-dir Dataset/PhishingBenchmark
```

---

## 📁 Repo Layout

```text
Cyber-Threat-Analyzer/
├── main.py                        # Core multi-modal CLI pipeline (CyberThreatAnalyzerV4)
├── web_app.py                     # Flask web server & upload/analysis API
├── evaluate.py                    # Frame-level metrics vs human annotations
├── baseline_comparison.py         # ML/DL baseline comparison & chart generator
├── ablation_study.py              # Modality ablation testing
├── phishing_benchmark.py          # External phishing screenshot benchmark
├── prompt_training_script.py      # CoOp learnable prompt tuning for CLIP
├── requirements.txt               # Python dependencies
├── modules/
│   ├── optimized_frame_processor.py   # Scene-aware adaptive frame extractor
│   ├── ui_region_excluder.py          # Region-aware UI labeling
│   ├── ocr_engine.py                  # EasyOCR text extraction wrapper
│   ├── application_detector.py        # Active app/window & website detection
│   ├── advanced_threat_detector.py    # Regex signatures + MITRE ATT&CK mapping
│   ├── clip_visual_classifier.py      # Zero-shot CLIP visual scene classifier
│   ├── behavioral_sequence_analyzer.py# Temporal multi-step attack tracker
│   ├── threat_fusion_engine.py        # Multi-modal fusion & risk scoring
│   └── nlp_caption_generator.py       # Forensic / legal / technical captioning
├── patterns/                      # Threat regex & phishing keyword databases
├── templates/ & static/           # Web UI frontend (HTML / CSS / JS)
├── Dataset/                       # Sample Safe & Threat screen recordings
├── Annotation/                    # Ground-truth JSON annotations
├── analysis/                      # Saved evaluation JSON outputs
└── results/                       # Generated benchmark charts & metric reports
```

---

## 🛠️ Tech Stack

- **Vision & Deep Learning**: PyTorch, HuggingFace `transformers` (CLIP ViT-B/32, FLAN-T5), OpenCV, `scikit-image`
- **OCR & Pattern Intelligence**: EasyOCR, custom regex signature DB + MITRE ATT&CK taxonomy
- **Web Interface**: Flask, Vanilla JS/CSS frontend with background worker threads & live progress polling
- **Evaluation & Visualization**: Pandas, NumPy, Matplotlib, Seaborn, Pytest

---

## 🎓 Built For Research & Real-World Forensics

If you're into **AI + Cybersecurity**, **Multi-Modal ML**, or **Digital Forensics**, feel free to ⭐ star the repo, fork it, and experiment with your own threat patterns or datasets!
