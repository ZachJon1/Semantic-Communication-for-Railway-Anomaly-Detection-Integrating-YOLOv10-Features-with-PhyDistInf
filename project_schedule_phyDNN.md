
# PhyDNN-Based Semantic Communication Project Schedule

**Duration:** Nov 1 – Dec 1, 2025  
**Goal:** Simulate and evaluate PhyDNN-based semantic communication on UAV anomaly detection features (YOLOv10).

---

## 🗓 Overview

| Week | Dates | Focus |
|------|--------|--------|
| 1 | Nov 1–7 | Setup and Baseline Tests |
| 2 | Nov 8–14 | Feature Integration & β-Sweep |
| 3 | Nov 15–21 | Channel Modeling & Evaluation |
| 4 | Nov 22–Dec 1 | Ablations & Reporting |

---

## Week 1 — Setup and Baseline
**Objective:** Build simulation environment and validate PhyDistInf with baseline data.

### Tasks
- [ ] Literature review on PhyDNN, Deep JSCC, Neurosurgeon.
- [x] Clone and set up PhyDistInf repo: `git clone https://github.com/AbdiMohammad/PhyDistInf`
- [x] Create environment and install dependencies (PyTorch, NumPy, etc.).
- [x] Implement AWGN channel layer (`y = x + N(0, σ²)`).
- [x] Run baseline PhyDNN tests on railway datasets (optical, thermal and combined).
- [x] Record baseline accuracy, payload, and latency.

### Deliverables
- Functional simulation environment  
- Baseline performance results  
- Short literature summary

---

## Week 2 — Feature Integration and β-Sweep
**Objective:** Integrate real anomaly features and analyze compression vs accuracy.

### Tasks
- [x] Extract YOLOv10 feature tensors (defect vs no-defect).  
- [x] Implement embedding layer δ = [e₁, …, eₘ].  
- [x] Train PhyDNN across β values {0.1, 0.3, 0.5, 1.0}.  
- [x] Plot accuracy vs compression trade-off.  
- [x] Compare payload vs raw feature transmission.

### Deliverables
- Feature extraction script  
- β-sweep plots and tables  
- Compression–accuracy trade-off report

---

## Week 3 — Channel Modeling and Evaluation
**Objective:** Add Rayleigh fading and test robustness.

### Tasks
- [x] Implement Rayleigh channel (`y = h*x + n`, h ~ CN(0,1)).  
- [x] Conduct SNR sweep: {4, 8, 12, 16, 20 dB}.  
- [x] Log and visualize (accuracy, payload, latency).  
- [x] Automate evaluations via `evaluate.py`.

### Deliverables
- Rayleigh channel implementation  
- Evaluation plots (SNR vs accuracy/latency)  
- Summary of robustness results

---

## Week 4 — Ablations and Reporting
**Objective:** Perform ablations, summarize results, and prepare documentation.

### Tasks
- [x] Compare PSK vs QAM modulation.  
- [x] Vary latent embedding sizes {8, 16, 32, 64}.  
- [x] Create tables for payload, accuracy, latency.  
- [ ] Finalize report and Beamer slides.  
- [ ] Connect findings to HICSS paper (YOLO baseline).

### Deliverables
- Ablation results and plots  
- Final report (PDF/LaTeX)  
- Presentation slides

---

## 📊 Final Output Summary

| Category | Deliverable |
|-----------|--------------|
| **Code** | PhyDNN simulator (AWGN & Rayleigh) integrated with YOLO features |
| **Data** | Railway anomaly dataset embeddings |
| **Metrics** | Accuracy, payload, latency, SNR robustness |
| **Docs** | Report + Beamer presentation |
| **Goal** | ≥10× payload reduction with near-baseline accuracy |

---
