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
3. **Adversarial Evasion Stress Test & Hardening (Phase 1C):** Simulated dust-transaction + lifespan camouflage attacks; out-of-distribution **Adversarial Hardening** recovered LightGBM Recall from **`10.6% → 71.1%` (+60.5 pp)** under strong camouflage (`+20 tx, +180d`) while preserving clean PR-AUC (`0.9772`).
4. **Distributed Systems Contribution #1 — Byzantine-Fault-Tolerant Federated Learning (Phase 3B):** Across `K = 5` Non-IID blockchain entities (Exchanges, Wallets, RPC, L2 Bridge) with **zero raw data sharing** (`14.31 MB` total over 25 rounds), `FedAvg` outperforms local silos by **+6.91 pp PR-AUC** (`0.8801 → 0.9492`). Under Byzantine gradient/label-flip poisoning (`f = 1/5` and `f = 2/5`), naive `FedAvg` collapses (`0.5243`), `Trimmed Mean (β=0.2)` breaks at `f = 2 > ⌊βK⌋`, and **`BFT Coordinate-wise Median`** survives even at **40% Byzantine fault (`0.9438` PR-AUC)**.
5. **Blockchain Systems Contribution #2 — First-$k$ Early Detection (% Saved ETH) & 12s Block SLA (Phase 3C):** Under a strict **FPR ≤ 2%** wallet-guard alert cap, **`Prefix-Aware LightGBM`** prevents **`50.3%`** of victim theft (`6,101 ETH`) on the **very first transaction (`k = 1`)** and **`79.5%` (`9,642 / 12,131 ETH`)** by **`k = 3`**. All models comfortably clear both the **100 ms Wallet-Guard SLA** and **12,000 ms Ethereum Block Slot Time** (`LightGBM`: `1.3 ms`, `TxTransformer GPU`: `4.2 ms`, `GraphSAGE 25.8k graph GPU`: `14.2 ms`, `GATv2 GPU`: `40.8 ms`).

---

## Featured Visuals (30 Figures @ 300 DPI in [`results/figures/`](results/figures/))

### 4-Generation Evolution (`XBlock MulDiGraph`, Random & Chronological Temporal Splits)
![4-Generation Benchmark](results/figures/25_gen4_transformer_and_trimodal_benchmark.png)

### GNN Latent Embeddings & GATv2 Mega-Hub Noise Filtering
![GNN Embeddings and GATv2 Attention](results/figures/23_gnn_embeddings_and_gat_attention.png)

### Byzantine-Fault-Tolerant Federated Phishing Detection (`K = 5` Non-IID Blockchain Nodes)
![BFT Federated Learning](results/figures/28_byzantine_fault_tolerance_fl.png)

### Real-Time First-$k$ Early Detection (% Prevented ETH) & Ethereum 12s Block SLA
![Early Detection and Saved ETH](results/figures/29_early_detection_and_saved_eth.png)
![Ethereum Block SLA Latency](results/figures/30_ethereum_block_sla_latency.png)

---

## Repository Structure

```text
Phishing-Address-Detection-Using-Ethereum-Transaction-Data/
├── README.md
├── PROJECT_REPORT.md                       # Comprehensive Turkish report & slide guide
├── ethereum_phishing_detection.ipynb       # Interactive presentation notebook (all 30 charts)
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
│   └── 12_early_detection_and_block_sla.py # Phase 3: First-k streaming (% Saved ETH) & 12s Block SLA
└── results/
    ├── figures/                            # 30 publication-ready 300 DPI PNG visualizations
    ├── tables/                             # 22 CSV & JSON benchmark/SHAP/BFT/SLA tables
    └── data/                               # Clean tabular CSVs (PyG .pt caches generated by scripts 07 & 09)
```

---

## Reproducing the Pipeline

```bash
pip install -r requirements.txt

# Phase 2 & 3 (requires XBlock MulDiGraph via kagglehub + CUDA GPU recommended)
python src/07_muldigraph_subgraph_and_features.py
python src/08_gnn_and_hybrid_benchmark.py
python src/09_extract_tx_sequences.py
python src/10_gen4_tx_transformer_and_trimodal.py
python src/11_bft_federated_learning.py
python src/12_early_detection_and_block_sla.py
```
