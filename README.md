# AI-Driven Satellite Image Semantic Search and Temporal Change Detection System

**A Research Study in Artificial Intelligence, Machine Learning, Computer Vision, and Geospatial AI**

[![Project Track](https://img.shields.io/badge/Academic%20Track-Final--Year%20B.Tech%20CSE%20(AI%2FML)-blue)](#)
[![Execution Platform](https://img.shields.io/badge/Compute-Commodity%20CPU%20Only-brightgreen)](#)
[![Status](https://img.shields.io/badge/Milestones-M1%20through%20M6%20Completed-success)](#)

---

## 1. Project Overview

This project is a research-oriented study investigating two fundamental computer vision capabilities applied to remote sensing and Earth observation:

1. **Semantic Satellite Image Retrieval:** Cross-modal search enabling users to discover remote sensing scenes through natural-language queries (e.g., *"areas with newly built-up zones near rivers"*), comparing classical text-tag matching against dual-encoder vision-language embeddings indexed with FAISS.
2. **Bi-Temporal Change Detection:** Pixel-level and patch-level change detection between co-registered optical satellite image pairs ($T_1, T_2$), with special focus on quantifying and mitigating false-alarm detections induced by non-ground changes (illumination disparities, seasonal vegetation phenology, cloud shadows, and geometric misregistration).

---

## 2. Core Principles & Computational Constraints

- **Strict Empirical Research Philosophy:** All conclusions must be supported by reproducible experiments, comparative baseline evaluations, ablation studies, and failure-mode analysis. We make zero assumptions of prior superiority for any proposed model.
- **Strict CPU-Only Execution:** Designed to execute on standard student laptops without requiring discrete CUDA GPUs, cloud compute, or paid proprietary AI APIs.
- **Anti-Fabrication Standards:** Strict separation between verified literature, working assumptions, proposed hypotheses, and experimentally established findings.

---

## 3. Team Structure & 15-Milestone Roadmap

The project is organized into 15 structured milestones, with 5 primary milestones assigned to each team member:

| Member | Role | Assigned Milestones |
| :--- | :--- | :--- |
| **Rahul** | Team Lead | **M1** (Architecture & Definition), **M4** (Retrieval Baseline), **M7** (VLM Integration), **M10** (FAISS Index Tuning), **M13** (System Integration & API) |
| **Tanishka Mukhi** | Research Contributor | **M2** (Dataset Pipeline), **M5** (Classical CD Baselines), **M8** (Learned CD Model), **M11** (Robustness & Perturbations), **M14** (Analyst Interface) |
| **Adishri Abro** | Research Contributor | **M3** (Literature & Baselines), **M6** (Evaluation Suite & Diagnostics), **M9** (False-Alarm Diagnostics), **M12** (Comprehensive Profiling), **M15** (Final Research Thesis) |

---

## 4. Research Documentation Index

The research foundation is documented in detail across the following records:

- [`literature_review.md`](./literature_review.md) — Comprehensive literature review, citation audit, research gaps, novelty classification, and verified references.
- [`metrics.md`](./metrics.md) — Formal mathematical and operational specifications for retrieval, change-detection, computational, and perturbation metrics.
- [`research_questions.md`](./research_questions.md) — Formal research problem, research questions (RQ1–RQ4), formal hypotheses (H1–H4), and variables.
- [`experiment_plan.md`](./experiment_plan.md) — Empirical experimental protocols, candidate models, false-alarm perturbation tests, and ablation studies.
- [`data_card.md`](./data_card.md) — Authoritative data cards for LEVIR-CD and RSICD datasets.
- [`PRD.md`](./PRD.md) — Product / Research Requirements Document (problem statement, requirements, constraints, system boundaries).
- [`research_findings.md`](./research_findings.md) — Empirical research findings, verified benchmark metrics, leakage audit, and scientific insights.
- [`docs/m4_semantic_retrieval.md`](./docs/m4_semantic_retrieval.md) — Comprehensive empirical benchmark report for Milestone 4 (Leakage-controlled BM25 vs. Zero-Shot CLIP ViT-B/32 on CPU).
- [`docs/m5_classical_change_detection.md`](./docs/m5_classical_change_detection.md) — Comprehensive empirical benchmark report for Milestone 5 (B1 Pixel Diff, B2 SSIM, B3 CVA on LEVIR-CD under CPU constraints).
- [`docs/m5_implementation_report.md`](./docs/m5_implementation_report.md) — Formal completion report for Milestone 5.
- [`docs/m6_implementation_report.md`](./docs/m6_implementation_report.md) — Formal research report for Milestone 6 (False-Alarm Analysis & Controlled Perturbation Robustness Evaluation).
- [`docs/integration_test_plan.md`](./docs/integration_test_plan.md) — M1–M4 Full Integration Test Plan and Specification Matrix (INT-M1 to INT-E2E).
- [`docs/integration_test_report.md`](./docs/integration_test_report.md) — M1–M4 Integration Test Execution Report, Data Integrity Audit, and Failure History.
- [`architecture.md`](./architecture.md) — 8-layer decoupled modular architecture, data flows, CPU execution strategies, and milestone dependencies.
- [`decision_log.md`](./decision_log.md) — Formal record of architectural, technical, and research decisions (DEC-001 through DEC-035).
- [`devlog.md`](./devlog.md) — Chronological engineering and research progress log.

---

## 5. Production Deployment Architecture (Render Free Tier — $0/Month)

The system supports a dual-profile execution model that strictly separates public demonstration serving on free-tier cloud infrastructure from compute-intensive local research.

```
                           +-------------------------------------+
                           |            User Browser             |
                           +------------------+------------------+
                                              |
                                              | HTTP / REST
                                              v
                           +-------------------------------------+
                           |      Render Free Web Service        |
                           |   (Python 3.10, 512 MB RAM Cap)     |
                           +------------------+------------------+
                                              |
                                              v
                           +-------------------------------------+
                           |           FastAPI Backend           |
                           |          (src/api/app.py)           |
                           +------------------+------------------+
                                              |
               +------------------------------+------------------------------+
               |                              |                              |
               v                              v                              v
+-----------------------------+ +-----------------------------+ +-----------------------------+
|    BM25 Lexical Search      | |   Precomputed LEVIR-CD      | |    Demo Gallery & Static    |
|  - Tokenized RSICD corpus   | |        Benchmarks           | |          Frontend         |
|  - Zero PyTorch / No CLIP   | |  - M11 statistical records  | |  - HTML5 / CSS3 / Vanilla JS|
|  - Latency < 20ms           | |  - Precomputed scene metrics| |  - Zero framework overhead  |
|  - Memory < 15MB            | |  - Pure NumPy visualizations| |  - CDN / Cache-Control      |
+-----------------------------+ +-----------------------------+ +-----------------------------+
```

### Production Constraints & Guarantees
- **Monthly Cost:** $0.00 / month (Hosted on Render Free Tier).
- **Memory Footprint:** Strictly capped below 512 MB RAM (measured idle memory: ~133 MB; peak memory during 1024x1024 demo image processing: ~443 MB).
- **Disabled in Production Profile:** PyTorch model weights, Hugging Face Transformers, CLIP downloads, FAISS index builds, local classical/deep change detection inference, and local OpenCV operations.
- **Enabled in Production Profile:** Pure-Python BM25 lexical search, precomputed LEVIR-CD benchmark telemetry, representative satellite demo gallery, static frontend delivery, and `/api/health` monitoring.
- **Research Preservation:** All deep learning checkpoints, PyTorch models (FC-Siam-diff, SNUNet, BIT-CD, QAT-CD), Streamlit dashboards, and evaluation scripts remain 100% intact and preserved for local CPU research.

---

## 6. Execution Profiles

The system dynamically switches between two execution profiles via the `PRODUCTION_PROFILE` environment variable:

| Feature / Subsystem | `PRODUCTION_PROFILE=render_free` (Default) | `PRODUCTION_PROFILE=full` (Research Mode) |
| :--- | :--- | :--- |
| **Target Environment** | Render Free Tier ($0/mo, 512MB RAM cap) | Local Student Workstation / CPU Lab Server |
| **Dependencies** | [`requirements-render-free.txt`](./requirements-render-free.txt) | [`requirements.txt`](./requirements.txt) |
| **Search Engine** | Pure-Python BM25 Lexical Retrieval | Dual-Encoder CLIP ViT-B/32 + FAISS Index |
| **Change Detection** | Precomputed LEVIR-CD Research Telemetry | Live Patch-Based PyTorch Inference (B1-B3, M7-M10) |
| **Temporal Alignment** | Synthetic Registration & VARI Greenness | Two-Stage OpenCV ORB + ECC Co-Registration |
| **PyTorch & Transformers**| **Excluded from sys.modules** | Loaded on-demand into CPU memory |
| **Streamlit Interface** | Disabled | Fully Accessible (`streamlit run app.py`) |

---

## 7. Render Free Deployment Guide

Follow these steps to deploy the application on Render Free ($0/month):

### Step 1: Fork or Push Working Branch
Ensure your changes are pushed to GitHub on branch `phase2/render-free-profile` (or `main` when approved).

### Step 2: Create a New Web Service on Render
1. Log in to your [Render Dashboard](https://dashboard.render.com/).
2. Click **New +** and select **Web Service**.
3. Connect your GitHub repository: `AI-Driven-Satellite-Image-Semantic-Search-and-Temporal-Change-Detection-System`.
4. Configure service settings:
   - **Name:** `satellite-ai-system`
   - **Region:** Any (e.g., `Oregon (US West)`)
   - **Branch:** `phase2/render-free-profile`
   - **Runtime:** `Python 3`
   - **Build Command:** `./build.sh`
   - **Start Command:** `python run_web.py`
   - **Instance Type:** `Free` ($0/mo)

### Step 3: Configure Environment Variables
In the **Environment** tab, configure the following variables:

| Key | Recommended Value | Purpose |
| :--- | :--- | :--- |
| `PRODUCTION_PROFILE` | `render_free` | Forces lightweight mode (no PyTorch/Transformers) |
| `RENDER_FREE` | `1` | Enables precomputed benchmark outputs |
| `PYTHON_VERSION` | `3.10.18` | Enforces tested Python runtime |
| `PYTHONPATH` | `.` | Sets workspace root for module resolution |
| `HOST` | `0.0.0.0` | Binds to public network interface |
| `CORS_ORIGINS` | `*` | Enables frontend API communication |
| `GROQ_API_KEY` | *(Optional)* | Enables optional LLM natural language explanations |

### Step 4: Health Check & Deployment Verification
Render will automatically monitor `/api/health`. Once the build completes:
1. Access the web interface at `https://<your-service-name>.onrender.com`.
2. Verify that `/api/health` returns `status: 200 OK` with `"profile": "render_free"`.
3. Test natural language search (e.g., *"commercial airport runway"*).
4. Inspect precomputed change detection outputs on verified LEVIR-CD test scenes.

---

## 8. Local Research Setup (Complete Scientific Suite)

To run the complete deep learning research environment, model training, and Streamlit interface locally:

### 1. Clone Repository & Setup Environment
```bash
git clone https://github.com/rahul15-manch/AI-Driven-Satellite-Image-Semantic-Search-and-Temporal-Change-Detection-System.git
cd AI-Driven-Satellite-Image-Semantic-Search-and-Temporal-Change-Detection-System

# Create clean virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Install CPU PyTorch and full research dependencies
python -m pip install --upgrade pip
python -m pip install torch>=2.0.0 torchvision>=0.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 2. Run Local Research Interfaces

**Option A: Launch FastAPI Backend in Full Research Profile**
```bash
PRODUCTION_PROFILE=full python run_web.py --port 8000
```

**Option B: Launch Streamlit Research Workspace**
```bash
streamlit run app.py
```

### 3. Run Automated Verification Tests
```bash
# Run lightweight production verification suite (Render Free profile)
PRODUCTION_PROFILE=render_free pytest tests/test_phase3_render_free.py tests/test_m12_api.py -v

# Run full research test suite (including live PyTorch detectors)
PRODUCTION_PROFILE=full pytest tests/test_temporal_api.py -v
```

---

## 9. Production Limitations & Design Notes

1. **Inactivity Sleep:** Render Free instances automatically spin down after 15 minutes of inactivity. The initial incoming request after spindown may take 30–50 seconds to complete cold startup.
2. **Lexical vs. Semantic Retrieval:** In `render_free` mode, search executes via BM25 over metadata tags and captions. Queries containing synonyms not present in the lexical corpus will return fewer matches than CLIP vector embeddings.
3. **Change Detection Outputs:** Under the free tier, model comparisons display precomputed research benchmarks generated during Milestone 11 on LEVIR-CD test scenes. Custom image uploads in free mode run synthetic difference calculations rather than live deep transformer forward passes.





