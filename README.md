# Phishing Address Detection Using Ethereum Transaction Data

**Distributed Systems & Blockchain Course Project — Full 4-Generation ML/GNN/Transformer Benchmark, Byzantine-Fault-Tolerant Federated Learning & Real-Time Streaming Detection**

> Detaylı Türkçe proje raporu ve sunum rehberi için bkz. [`PROJECT_REPORT.md`](PROJECT_REPORT.md) | İnteraktif sunum notebook'u: [`ethereum_phishing_detection.ipynb`](ethereum_phishing_detection.ipynb)

---

## Key Highlights & Contributions

This project spans two real Ethereum benchmark datasets — **Kaggle Ethereum Fraud Detection (`9,816` unique addresses)** and **XBlock `MulDiGraph` (`2,973,489` nodes / `13,551,303` timestamped edges)** — and delivers:

1. **Data Leakage Audit & Ablation (Phase 1):** Exposed a critical ERC-20 scraper artifact in the Kaggle dataset (`100%` of `829` `NaN` rows are Fraud; `100%` of `4,399` zero rows are Normal), proving naive `NaN` retention inflates F1 to `0.9639` (`53.7%` SHAP locked on missingness) while `NaN → 0` harmonization restores genuine behavioral attribution to **`82.3%`**.
2. **Full 4-Generation Evolution + Tri-Modal Hybrid (Phases 1–3A):** Compared **Gen 1** (Tabular & `+NetworkX` GBDTs), **Gen 2** (ETH-Weighted Random-Walk Embeddings), **Gen 3** (PyTorch Geometric `GCN`, `GraphSAGE`, Edge-Aware `GATv2`), **Gen 4** (BERT4ETH-inspired Self-Supervised MTM `TxTransformer`), and **Tri-Modal Hybrid** (`LMAE4Eth`-inspired) under both **Stratified Random** and **Chronological Temporal Splits** on an **NVIDIA RTX 4060 GPU**.
   - **Chronological Future-Wave Champion:** `Tri-Modal Hybrid (TxTransformer + GraphSAGE + LightGBM)` achieves **PR-AUC = `0.9800`**; `Tri-Modal Fusion` achieves **ROC-AUC = `0.9928`**, **F1 = `0.9287`**, **Recall = `96.10%`**.
   - **GATv2 Hub-Noise Filtering Proof:** Automatically suppresses attention on Mega-Hub exchanges (`deg > 500`, `α ≈ 0.010`) and focuses **6× higher attention** on individual victim inflows (`α ≈ 0.064–0.068`).
3. **Adversarial Evasion Stress Test & Hardening (Phase 1C — `adversarial_robustness_results.csv` & `adversarial_summary.json`):** Simulated dust-transaction + lifespan camouflage attacks; out-of-distribution **Adversarial Hardening** preserved clean PR-AUC (`0.9777 → 0.9772`) while recovering LightGBM Recall from **`10.6% → 71.1%` (+60.5 pp; F1 `0.184 → 0.804`)** under **L4 Strong (`+20 tx, +180d`)** and from **`1.6% → 33.7%` (21×; F1 `0.030 → 0.484`)** under **L5 Heavy (`+40 tx, +365d`)** camouflage.
4. **Distributed Systems Contribution #1 — Real Multi-Process TCP Federated Learning, Async Staleness & SOTA BFT (`Multi-Krum` / `Bulyan` vs. `ALIE` & `Min-Max`) (Phases 3B & 4A–4B):**
   - **Topology-Driven `K = 7` Hub Partitioning + Real Multi-Process TCP Runtime:** Spawned `7` independent OS processes over real localhost TCP sockets with emulated WAN stragglers & `25%` node churn — staleness-damped **`Async FedAsync`** converges **`1.90×` faster** in wall-clock time (`5.05s` vs `9.61s`) with higher PR-AUC (`0.9546` vs `0.9490`).
   - **SOTA BFT Security Audit (`K = 7`):** Compared `FedAvg`, `Coord-Median`, `Trimmed Mean`, **`Multi-Krum` (NeurIPS'17)**, and **`Bulyan` (ICML'18)** against `Sign-Flip`, **Stealthy `ALIE` (NeurIPS'19)**, and **Adaptive `Min-Max` (NDSS'21)**. Within Bulyan's certified quorum (`f = 1/7`, $K \ge 4f+3$), `Bulyan` leads (`0.9614` PR-AUC); once `f = 2/7` violates $4f+3$, diameter-bounded `Min-Max` degrades `Multi-Krum` (`0.850`) and `Bulyan` (`0.742`) while coordinate-wise `Median` (`0.952`) & `Trimmed Mean` (`0.953`) hold firm!
5. **Blockchain Systems Contribution #2 — Behavioral First-$k$ Early Detection, Alert-Fatigue Pareto & 12s Block SLA (Phases 3C & 4C):**
   - **Realistic Behavioral Economics (100-Seed Monte Carlo):** Reframed `79.6%` (`9,653 / 12,131 ETH`) strictly as the **Theoretical Hard-Block Ceiling** (`100%` compliance, `Δ = 0` delay); realistic **Active Interstitial Warnings (`c = 70%, Δ = 1 tx`)** prevent **`54.7%` (`~6,632 ETH`)**, while **Soft Banners (`c = 40%, Δ = 1 tx`)** prevent **`31.4%`**. Operating at `FPR = 1.0%` (`9.8` false warnings / 1,000 legit accounts) captures `98%` of max economic protection with **`4.3×` less alert fatigue** than `FPR = 5%`.
   - **Real-Time Consensus SLA:** All models comfortably pass both the **100 ms Wallet-Guard SLA** and **12,000 ms Ethereum Block Slot Time** (`LightGBM`: `1.3 ms`, `TxTransformer GPU`: `4.2 ms`, `GraphSAGE 25.8k graph GPU`: `14.2 ms`, `GATv2 GPU`: `40.8 ms`).

---

## Featured Visuals (33 Figures in [`results/figures/`](results/figures/))

### 4-Generation Evolution (`XBlock MulDiGraph`, Random & Chronological Temporal Splits)
![4-Generation Benchmark](results/figures/25_gen4_transformer_and_trimodal_benchmark.png)

### GNN Latent Embeddings & GATv2 Mega-Hub Noise Filtering
![GNN Embeddings and GATv2 Attention](results/figures/23_gnn_embeddings_and_gat_attention.png)

### Real Multi-Process TCP Async FL & SOTA BFT (`Multi-Krum` / `Bulyan` vs. `ALIE` & `Min-Max`)
![Multi-Process TCP Async FL](results/figures/31_distributed_tcp_async_churn.png)
![BFT Krum Bulyan Adaptive Attacks](results/figures/32_bft_krum_bulyan_adaptive_attacks.png)

### Behavioral Economic Sensitivity (User Compliance × Delay) & Ethereum 12s Block SLA
![Behavioral Economic Sensitivity](results/figures/33_economic_sensitivity_user_behavior.png)
![Ethereum Block SLA Latency](results/figures/30_ethereum_block_sla_latency.png)

---

## Repository Structure

```text
Phishing-Address-Detection-Using-Ethereum-Transaction-Data/
├── README.md
├── PROJECT_REPORT.md                       # Comprehensive Turkish report & slide guide
├── ethereum_phishing_detection.ipynb       # Interactive presentation notebook (all 33 charts)
├── requirements.txt
├── src/
│   ├── 01_eda_and_audit.py                 # Phase 1: Kaggle EDA & ERC-20 NaN leakage audit
│   ├── 02_model_benchmark.py               # Phase 1: LightGBM/XGBoost/CatBoost x Baseline/SMOTE/SPW
│   ├── 03_shap_explainability.py           # Phase 1: TreeSHAP global, cross-model, dependence & local cases
│   ├── 04_feature_eng_and_ablation.py      # Phase 1: Leakage ablation & 12 domain behavioral ratios
│   ├── 05_extended_benchmark_and_optuna.py # Phase 1: 9-paradigm ladder (Focal Loss MLP, Optuna, Calibration)
│   ├── 06_adversarial_robustness.py        # Phase 1: Camouflage evasion stress test & adversarial hardening
│   ├── 07_muldigraph_subgraph_and_features.py # Phase 2: XBlock MulDiGraph subgraph & NetworkX topology
│   ├── 08_gnn_and_hybrid_benchmark.py      # Phase 2: PyG GCN/GraphSAGE/GATv2 + Hybrid GNN+LightGBM (GPU)
│   ├── 09_extract_tx_sequences.py          # Phase 3: Chronological transaction sequence extraction (L=64)
│   ├── 10_gen4_tx_transformer_and_trimodal.py # Phase 3: Gen 4 MTM TxTransformer + Tri-Modal Hybrid (GPU)
│   ├── 11_bft_federated_learning.py        # Phase 3: BFT Federated Learning (FedAvg vs Trimmed Mean vs Median)
│   ├── 12_early_detection_and_block_sla.py # Phase 3: First-k streaming (% Saved ETH) & 12s Block SLA
│   ├── 13_distributed_async_bft_fl.py      # Phase 4: Real Multi-Process TCP FL + Hub Partition + Stragglers + FedAsync
│   ├── 14_bft_krum_bulyan_adaptive.py      # Phase 4: Multi-Krum & Bulyan vs Stealthy ALIE & Min-Max Adaptive Attacks
│   └── 15_economic_sensitivity_user_behavior.py # Phase 4: 2D Compliance x Delay Sensitivity & Alert-Fatigue Pareto
└── results/
    ├── figures/                            # 33 publication-ready 300 DPI PNG visualizations
    ├── tables/                             # 29 CSV & JSON benchmark/SHAP/BFT/SLA/sensitivity tables
    └── data/                               # Clean tabular CSVs (PyG .pt caches generated by scripts 07 & 09)
```

---

## Reproducing the Pipeline

```bash
pip install -r requirements.txt

# Phase 2, 3 & 4 (requires XBlock MulDiGraph via kagglehub + CUDA GPU recommended)
python src/07_muldigraph_subgraph_and_features.py
python src/08_gnn_and_hybrid_benchmark.py
python src/09_extract_tx_sequences.py
python src/10_gen4_tx_transformer_and_trimodal.py
python src/11_bft_federated_learning.py
python src/12_early_detection_and_block_sla.py
python src/13_distributed_async_bft_fl.py
python src/14_bft_krum_bulyan_adaptive.py
python src/15_economic_sensitivity_user_behavior.py
```
