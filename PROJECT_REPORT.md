# Phishing Address Detection Using Ethereum Transaction Data
**Dağıtık Sistemler & Blockchain Ders Projesi — Kapsamlı Araştırma Raporu ve Sunum Kaynağı**
*(Faz 1: Tabular A+ | Faz 2: XBlock MulDiGraph & PyG GNN | Faz 3: 4. Nesil TxTransformer, BFT Federe Öğrenme, İlk-$k$ Erken Tespit & 12s Blok SLA)*

---

## 1. Proje Mimarisi ve Özgün Katkılarımız
Bu çalışma, Ethereum oltalama (phishing) tespit literatüründeki **tüm 4 nesil modeli** (1. Nesil Tabular/NetworkX → 2. Nesil Ağırlıklı Yürüyüş → 3. Nesil PyTorch Geometric GNN → 4. Nesil Ön-Eğitimli İşlem Sekansı Transformer'ı → Üçlü Hibrit) iki gerçek veri seti üzerinde karşılaştırmanın ötesine geçerek, **Dağıtık Sistemler ve Blokzincir** dersinin özüne doğrudan dokunan **4 özgün sistem katkısı** sunmaktadır:

1. **Veri Sızıntısı Ablasyonu (Bilimsel Güvenilirlik):** Kaggle veri setindeki `ERC-20 NaN` scraper kodlama artefaktının modelleri yapay olarak nasıl şişirdiği (`SHAP %53,7`) ve `NaN → 0` harmonizasyonuyla gerçek ETH davranışlarının payının `%82,3`'e çıktığı kanıtlandı.
2. **Adversarial Kamuflaj Saldırısı & Savunması:** Saldırganların sahte işlemlerle hesap ömrünü uzatarak standart modelleri `%10` Recall bandına çökerttiği; dağılım-ayrıştırılmış **Adversarial Hardening** ile Recall'un `+60,5 puan` kurtarıldığı gösterildi.
3. **Bizans Hata Toleranslı Federe Öğrenme (Dağıtık Sistemler Katkısı #1):** 5 farklı Non-IID blokzincir düğümü (*Borsa-A, Borsa-B, Cüzdan-Guard, RPC, L2-Köprü*) arasında ham veri paylaşmadan `FedAvg` ve **Bizans (Byzantine) Zehirleme Saldırıları (`f=1/5` ve `f=2/5`)** altında **`BFT Trimmed Mean`** ile **`BFT Coordinate-wise Median`** kırılma sınırları (`f < K/3` vs `f < K/2`) deneysel olarak doğrulandı.
4. **Gerçek Zamanlı Akış: İlk-$k$ Erken Tespit (% Kurtarılan ETH) & 12s Ethereum Blok SLA (Blokzincir Sistem Katkısı #2):** İşlemler akarken sıkı `%2` yanlış alarm sınırında ilk 3 işlemde **çalınacak ETH'nin %79,5'inin (`9.642 / 12.131 ETH`) kurtarılabileceği** ve tüm modellerin RTX 4060 GPU üzerinde **100 ms Cüzdan-Koruma SLA** ile **12.000 ms Ethereum Blok Süresi** altında çalıştığı kanıtlandı.

Toplam Çıktı: **30 adet 300 DPI grafik** (`results/figures/01`–`30`), **22 adet CSV/JSON sonuç tablosu** (`results/tables/`), **12 modüler Python betiği** (`src/01`–`src/12`).

---

## 2. Faz 1 Özeti — Kaggle Tabular A+ (`01`–`18`)
- **Veri Denetimi (`01`–`04`, `14`):** `9.841` satır → `9.816` benzersiz adres (`7.637` Normal, `2.179` Phishing, oran `3,50:1`), `38` temiz özellik (`+12` alan-odaklı `FE_*` oranı = `50` özellik). Ham `Index` + `ERC-20 NaN` ile F1 `0.9696` (gerçek ETH davranışı SHAP payı sadece `%36,8`); sızıntısız temiz veride F1 `0.9296` (gerçek ETH davranışı **`%82,3`**).
- **Dengesizlik Stratejileri (`05`–`09`):** `LightGBM`, `XGBoost`, `CatBoost` tamamında `scale_pos_weight`, `SMOTE`'u hem Test PR-AUC/F1/Recall'da geçti hem %25–35 daha hızlı çalıştı. En iyi 38-özellik F1: **`LightGBM | scale_pos_weight` (`0.9296`, PR-AUC `0.9797`)**; en yüksek GBDT Recall: **`CatBoost | scale_pos_weight` (`%92,20`)**.
- **9 Paradigmalık Merdiven & Kalibrasyon (`15`–`17`):** `Logistic Regression (F1=0.7713)` → `Balanced Bagging (0.8816)` → **`PyTorch Focal Loss MLP (En Yüksek Recall = %93,12)`** → `Random Forest (0.9082)` → `GBDT'ler (0.914–0.919)` → `Optuna LightGBM (PR-AUC=0.9777)` → `GBDT Soft Ensemble (F1=0.9192)`. **Isotonic Calibration** kalibrasyon hatasını **%60 azalttı** (`ECE: 0.0239 → 0.0096`).
- **SHAP (`10`–`13`):** Tüm modeller `Unique Received From Addresses`, `avg val received`, `Time Diff between first and last (Mins)` (Phishing medyan `5,2 gün` vs Normal `81 gün`) ve `Avg min between received tnx` (`82,1 dk` vs `1.403,4 dk`) üzerinde uzlaştı.
- **Adversarial Kamuflaj (`18`):** L4 (`+20 tx, +180g`) saldırısında standart LightGBM Recall'u `%10,6`'ya düşerken, kestirmesiz **Adversarial Hardening** ile **`%71,1` (+60,5 puan)** korundu (temiz PR-AUC `0.9772` korunarak).

---

## 3. Faz 2 & Faz 3A — 4 Nesil Evrim: `XBlock MulDiGraph` Üzerinde GNN, Gen 4 `TxTransformer` ve Üçlü Hibrit (`19`–`26`)

`2.973.489` düğüm / `13.551.303` kenarlı `MulDiGraph.pkl` içinden BFS sınır sızıntısını önleyen **25.892 düğümlü / 224.304 yönlü kenarlı alt-graf** (`1.165` Phishing + `5.825` aktif iç Normal) ve her hesap için **kronolojik işlem sekansları (`L ≤ 64`, 6D token)** çıkarıldı.

| Nesil | Model (RTX 4060 GPU + CPU) | Rastgele: **PR-AUC** | Rastgele: **ROC-AUC** | Rastgele: **F1** | Rastgele: **Recall** | **Zaman Split (Gelecek): PR-AUC** | **Zaman Split: ROC-AUC** | **Zaman Split: F1** | **Zaman Split: Recall** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gen 1A** | LightGBM (Sadece Tabular, 18f) | 0.9552 | 0.9880 | 0.8828 | 0.9056 | 0.9522 | 0.9808 | 0.8722 | 0.8552 |
| **Gen 1B** | LightGBM (+NetworkX, 22f) | 0.9686 | 0.9950 | 0.9251 | 0.9270 | 0.9634 | 0.9878 | 0.9026 | 0.8774 |
| **Gen 2** | Weighted-Walk Emb + LightGBM | 0.9696 | 0.9949 | 0.9319 | 0.9399 | 0.9750 | 0.9909 | 0.9220 | 0.8886 |
| **Gen 3** | PyG GCN (RTX 4060 GPU) | **0.9836** | 0.9954 | 0.9471 | 0.9614 | 0.9629 | 0.9832 | 0.9017 | 0.9331 |
| **Gen 3** | PyG GraphSAGE (RTX 4060 GPU) | 0.9721 | 0.9960 | 0.9399 | 0.9399 | 0.9700 | 0.9895 | 0.9119 | 0.8942 |
| **Gen 3** | PyG GATv2 Edge-Aware (GPU) | 0.9764 | 0.9943 | 0.9237 | 0.9614 | 0.9590 | 0.9850 | 0.9011 | 0.9136 |
| **Gen 4** | TxTransformer (Sıfırdan, GPU) | 0.9389 | 0.9892 | 0.9023 | 0.9313 | 0.9461 | 0.9834 | 0.8877 | 0.9025 |
| **Gen 4** | **TxTransformer (MTM Ön-Eğitimli)** | 0.9678 | 0.9923 | 0.9106 | 0.9185 | 0.9350 | 0.9812 | 0.8855 | 0.8830 |
| **Tri-Modal** | **Tri-Modal Hybrid (Tx+SAGE+LGB)** | 0.9734 | 0.9950 | 0.9241 | 0.9142 | **0.9800** | 0.9921 | 0.9249 | 0.8914 |
| **Tri-Modal** | **Tri-Modal Fusion (LGB+SAGE+Tx)** | 0.9780 | **0.9966** | **0.9474** | **0.9657** | 0.9784 | **0.9928** | **0.9287** | **0.9610** |

> **Temel Bilimsel Kanıtlar:**
> - **BERT4ETH-tarzı MTM Öz-Denetimli Ön-Eğitim:** Rastgele bölünmede `TxTransformer` PR-AUC skorunu **`0.9389 → 0.9678` (+2,89 puan)** artırdı (`26_transformer_pretraining_and_seq_attention.png`).
> - **LMAE4Eth-tarzı Üçlü Hibrit Liderliği:** Gelecek phishing dalgalarını ölçen **Kronolojik Zamansal Split'te** `Tri-Modal Hybrid` **PR-AUC=`0.9800`** ve `Tri-Modal Fusion` **ROC-AUC=`0.9928` / Recall=`%96,10`** ile tüm tekil nesilleri geride bıraktı!
> - **GATv2 Hub-Gürültüsü Filtreleme (`23`):** Phishing hesaplarında GATv2, Mega-Hub borsalara (`deg > 500`) verdiği dikkati `α ≈ 0.010`'a bastırıp düşük dereceli kurban kenarlarına **6 kat daha fazla (`α ≈ 0.064–0.068`)** odaklandı.

![4 Nesil Evrim Kıyaslaması](results/figures/25_gen4_transformer_and_trimodal_benchmark.png)

---

## 4. Faz 3B — Dağıtık Sistemler Katkısı #1: Bizans Hata Toleranslı (BFT) Federe Phishing Tespiti (`27`–`28`)

5 Non-IID blokzincir kurumu (*Exchange-A [%7,7 phish], Exchange-B [%15,3], Wallet-Guard [%34,0], RPC-Provider [%9,1], L2-Bridge [%21,0]*) arasında ham veri paylaşmadan `FedPhishNet` (`15.009` parametre = **`58,63 KB`**, 25 tur toplam ağ trafiği yalnızca **`14,31 MB`**) ile dağıtık öğrenme yürütüldü:

| Dağıtık Öğrenme Rejimi (`K = 5` Non-IID Düğüm, 25 Tur) | Bizans Düğüm (`f`) | Test PR-AUC | Test F1 | Test Recall | Dağıtık Sistem Yorumu |
|---|---:|---:|---:|---:|---|
| Merkezi Üst Sınır (Gizlilik İhlali) | 0 | 0.9401 | 0.8998 | 0.9442 | Tüm ham verilerin tek sunucuda toplanması |
| **İzole Yerel Silolar (5 Düğüm Ort. / Min)** | 0 | **0.8801** (Min `0.8127`) | 0.8391 | 0.8438 | İşbirliği yok → görünmeyen phishing dalgaları kaçıyor |
| **Merkeziyetsiz `FedAvg` (Benign, `14.3 MB`)** | 0 | **0.9492** | **0.8983** | 0.9099 | **0 ham veri paylaşımı**, silolara **+6,91 puan** kazanç! |
| Standart `FedAvg` (Bizans Zehirleme) | 1 / 5 (%20) | 0.7680 | 0.7564 | 0.6996 | **Çöktü (-18,1 puan)!** |
| **`BFT Trimmed Mean` (`β = 0.2`)** | 1 / 5 (%20) | **0.9397** | **0.8954** | **0.9185** | `f ≤ ⌊βK⌋ = 1` sınırında tam koruma! |
| **`BFT Coordinate-wise Median`** | 1 / 5 (%20) | **0.9326** | **0.8950** | 0.9142 | Tam Bizans direnci! |
| Standart `FedAvg` (Ağır Bizans) | 2 / 5 (%40) | 0.5243 | 0.6376 | 0.5021 | Ağır çöküş |
| `BFT Trimmed Mean` (`β = 0.2`) | 2 / 5 (%40) | 0.2241 | 0.1181 | 0.0644 | Teorinin öngördüğü gibi `f=2 > k_trim=1` kırılması! |
| **`BFT Coordinate-wise Median`** | **2 / 5 (%40)** | **0.9438** | **0.8679** | **0.8884** | **`f < K/2` kırılma sınırı içinde ayakta kaldı!** |

![Bizans Hata Toleranslı Federe Öğrenme](results/figures/28_byzantine_fault_tolerance_fl.png)

---

## 5. Faz 3C — Blokzincir Sistem Katkısı #2: İlk-$k$ Erken Tespit (% Kurtarılan ETH) & 12s Blok SLA (`29`–`30`)

### 5.1 Nedensel İlk-$k$ Akış Tespiti ve Ekonomik Etki (Sıkı `FPR ≤ %2` Yanlış Alarm Sınırı)
Test havuzundaki `233` phishing hesabının toplam çaldığı **`12.131 ETH`** üzerinden gerçek zamanlı engelleme simülasyonu:

| Gözlenen İlk-$k$ İşlem | LightGBM PR-AUC | LightGBM Recall (@2% FPR) | **Kurtarılan ETH (LightGBM)** | TxTransformer PR-AUC | TxTransformer Recall (@2% FPR) | **Kurtarılan ETH (TxTransformer)** |
|---|---:|---:|---:|---:|---:|---:|
| **`k = 1` (İlk işlem!)** | 0.8262 | %51,1 | **%50,3 (`6.101 ETH`)** | 0.1031 | %0,4 | %0,2 (`25 ETH`) |
| **`k = 2`** | 0.8987 | %73,0 | **%67,6 (`8.202 ETH`)** | 0.6976 | %37,3 | %37,0 (`4.493 ETH`) |
| **`k = 3`** | **0.9395** | **%82,8** | **%79,5 (`9.642 ETH`)** | 0.9142 | %75,1 | **%71,8 (`8.706 ETH`)** |
| **`k = 10`** | 0.9366 | %84,1 | **%79,6 (`9.652 ETH`)** | **0.9434** | **%85,4** | %75,4 (`9.145 ETH`) |
| **`All (≤ 64)`** | 0.9643 | %92,7 | **%79,6 (`9.652 ETH`)** | **0.9678** | **%93,1** | %75,4 (`9.150 ETH`) |

### 5.2 Ethereum 12s Blok Süresi & 100ms Cüzdan-Koruma SLA Kıyaslaması (`30_ethereum_block_sla_latency.png`)

| Model & Donanım | 150-Tx Blok Gecikmesi (Medyan / P95) | Sürekli Kapasite (Adres/sn) | 100 ms Wallet-Guard SLA | 12.000 ms Ethereum Blok SLA |
|---|---:|---:|:---:|:---:|
| **LightGBM (CPU)** | **1,3 ms** / 1,7 ms | **114.683 addr/s** | ✅ (77× hızlı) | ✅ (9.200× hızlı) |
| **TxTransformer (RTX 4060 GPU)** | **4,2 ms** / 4,6 ms | **36.108 addr/s** | ✅ (24× hızlı) | ✅ (2.880× hızlı) |
| **GraphSAGE 25,8k Graf (RTX 4060)** | **14,2 ms** / 15,3 ms | **1.823.650 addr/s** | ✅ (7× hızlı) | ✅ (845× hızlı) |
| **GATv2 25,8k Graf (RTX 4060)** | **40,8 ms** / 42,4 ms | **634.467 addr/s** | ✅ (2,4× hızlı) | ✅ (294× hızlı) |
| **TxTransformer (CPU)** | 53,9 ms / 58,4 ms | 2.781 addr/s | ✅ (1,8× hızlı) | ✅ (222× hızlı) |

> **Önerilen İki Katmanlı Dağıtık Ethereum Düğüm Mimarisi:**  
> - **Katman 1 (Soğuk Başlangıç Mempool Koruması, $k \in [1, 5]$, `1,3 ms`):** `Prefix-Aware LightGBM` ilk 3 işlemde hırsızlığın **%79,5'ini** engeller.  
> - **Katman 2 (Derin Sekans + Graf Konsensüsü, $k \ge 10$, `4,2–14,2 ms` GPU):** `TxTransformer + GraphSAGE` uzun soluklu kampanyalarda en yüksek kesinlik (`PR-AUC = 0.9800`) sağlar; modeller kurumlar arasında **`BFT Coordinate-wise Median`** ile güvenli biçimde güncellenir!

![İlk-k Erken Tespit ve Kurtarılan ETH](results/figures/29_early_detection_and_saved_eth.png)

---

## 6. Tam Görsel Kataloğu (30 Grafik — 300 DPI, `results/figures/`)
- **Faz 1 (Kaggle Tabular A+):** `01`–`18` (EDA, ERC-20 `NaN` Sızıntısı, SMOTE vs SPW, SHAP, Özellik Mühendisliği, 9 Paradigma + Focal Loss MLP, Optuna & Isotonic Kalibrasyon, Adversarial Kamuflaj & Hardening)
- **Faz 2 (XBlock MulDiGraph & GNN):** `19`–`24` (Power-Law & Gerçek Phishing Ego-Ağı, Zaman Dalgaları, Gen 1→3→Hybrid, GPU Eğitim Eğrileri, GraphSAGE t-SNE & GATv2 Mega-Hub Dikkat Analizi, Hibrit SHAP)
- **Faz 3 (4. Nesil & Dağıtık Sistemler):**
  - `25_gen4_transformer_and_trimodal_benchmark.png` — Tüm 4 Nesil + Tri-Modal Evrim Kıyaslaması
  - `26_transformer_pretraining_and_seq_attention.png` — MTM Ön-Eğitim & Kronolojik Sekans Dikkat Haritası
  - `27_federated_noniid_and_communication.png` — 5 Non-IID Düğüm & Gizlilik Korumalı FedAvg Yakınsaması
  - `28_byzantine_fault_tolerance_fl.png` — Bizans Zehirleme (`f=1/5`, `f=2/5`) & BFT Kırılma Sınırı Kanıtı
  - `29_early_detection_and_saved_eth.png` — İlk-$k$ Erken Tespit & Kurtarılan ETH (`%79,5`, `9.642 ETH`)
  - `30_ethereum_block_sla_latency.png` — 100 ms Cüzdan SLA & 12.000 ms Ethereum Blok Süresi Gecikme/Kapasite Analizi
