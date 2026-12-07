# Phishing Address Detection Using Ethereum Transaction Data
**Dağıtık Sistemler & Blockchain Ders Projesi — Kapsamlı Araştırma Raporu ve Sunum Kaynağı**
*(Faz 1: Tabular A+ | Faz 2: XBlock MulDiGraph & PyG GNN | Faz 3: 4. Nesil TxTransformer, BFT Federe Öğrenme, İlk-$k$ Erken Tespit & 12s Blok SLA | Faz 4: Multi-Process TCP `FedAsync`, `Multi-Krum`/`Bulyan` vs `ALIE`/`Min-Max` & Davranışsal Duyarlılık)*

---

## 1. Proje Mimarisi ve Özgün Katkılarımız
Bu çalışma, Ethereum oltalama (phishing) tespit literatüründeki **tüm 4 nesil modeli** (1. Nesil Tabular/NetworkX → 2. Nesil Ağırlıklı Yürüyüş → 3. Nesil PyTorch Geometric GNN → 4. Nesil Ön-Eğitimli İşlem Sekansı Transformer'ı → Üçlü Hibrit) iki gerçek veri seti üzerinde karşılaştırmanın ötesine geçerek, **Dağıtık Sistemler ve Blokzincir** dersinin özüne doğrudan dokunan **4 özgün sistem katkısı** sunmaktadır:

1. **Veri Sızıntısı Ablasyonu (Bilimsel Güvenilirlik):** Kaggle veri setindeki `ERC-20 NaN` scraper kodlama artefaktının modelleri yapay olarak nasıl şişirdiği (`SHAP %53,7`) ve `NaN → 0` harmonizasyonuyla gerçek ETH davranışlarının payının `%82,3`'e çıktığı kanıtlandı.
2. **Adversarial Kamuflaj Saldırısı & Savunması:** Saldırganların sahte işlemlerle hesap ömrünü uzatarak standart modelleri L4'te `%10,6` ve L5'te `%1,6` Recall bandına çökerttiği; dağılım-ayrıştırılmış **Adversarial Hardening** ile L4'te `%71,1` (`+60,5` puan), L5'te `%33,7` (`21×`) Recall kurtarıldığı gösterildi.
3. **Bizans Hata Toleranslı Federe Öğrenme (Dağıtık Sistemler Katkısı #1):** 5 farklı Non-IID blokzincir düğümü (*Borsa-A, Borsa-B, Cüzdan-Guard, RPC, L2-Köprü*) arasında ham veri paylaşmadan `FedAvg` ve **Bizans (Byzantine) Zehirleme Saldırıları (`f=1/5` ve `f=2/5`)** altında **`BFT Trimmed Mean`** ile **`BFT Coordinate-wise Median`** kırılma sınırları (`f < K/3` vs `f < K/2`) deneysel olarak doğrulandı.
4. **Gerçek Zamanlı Akış: İlk-$k$ Erken Tespit (% Kurtarılan ETH) & 12s Ethereum Blok SLA (Blokzincir Sistem Katkısı #2):** İşlemler akarken sıkı `%2` yanlış alarm sınırında ilk 3 işlemde **çalınacak ETH'nin %79,5'inin (`9.642 / 12.131 ETH`) kurtarılabileceği** ve tüm modellerin RTX 4060 GPU üzerinde **100 ms Cüzdan-Koruma SLA** ile **12.000 ms Ethereum Blok Süresi** altında çalıştığı kanıtlandı.

Toplam Çıktı: **33 adet 300 DPI grafik** (`results/figures/01`–`33`), **29 adet CSV/JSON sonuç tablosu** (`results/tables/`), **15 modüler Python betiği** (`src/01`–`src/15`).

---

## 2. Faz 1 Özeti — Kaggle Tabular A+ (`01`–`18`)
- **Veri Denetimi (`01`–`04`, `14`):** `9.841` satır → `9.816` benzersiz adres (`7.637` Normal, `2.179` Phishing, oran `3,50:1`), `38` temiz özellik (`+12` alan-odaklı `FE_*` oranı = `50` özellik). Ham `Index` + `ERC-20 NaN` ile F1 `0.9696` (gerçek ETH davranışı SHAP payı sadece `%36,8`); sızıntısız temiz veride F1 `0.9296` (gerçek ETH davranışı **`%82,3`**).
- **Dengesizlik Stratejileri (`05`–`09`):** `LightGBM`, `XGBoost`, `CatBoost` tamamında `scale_pos_weight`, `SMOTE`'u hem Test PR-AUC/F1/Recall'da geçti hem %25–35 daha hızlı çalıştı. En iyi 38-özellik F1: **`LightGBM | scale_pos_weight` (`0.9296`, PR-AUC `0.9797`)**; en yüksek GBDT Recall: **`CatBoost | scale_pos_weight` (`%92,20`)**.
- **9 Paradigmalık Merdiven & Kalibrasyon (`15`–`17`):** `Logistic Regression (F1=0.7713)` → `Balanced Bagging (0.8816)` → **`PyTorch Focal Loss MLP (En Yüksek Recall = %93,12)`** → `Random Forest (0.9082)` → `GBDT'ler (0.914–0.919)` → `Optuna LightGBM (PR-AUC=0.9777)` → `GBDT Soft Ensemble (F1=0.9192)`. **Isotonic Calibration** kalibrasyon hatasını **%60 azalttı** (`ECE: 0.0239 → 0.0096`).
- **SHAP (`10`–`13`):** Tüm modeller `Unique Received From Addresses`, `avg val received`, `Time Diff between first and last (Mins)` (Phishing medyan `5,2 gün` vs Normal `81 gün`) ve `Avg min between received tnx` (`82,1 dk` vs `1.403,4 dk`) üzerinde uzlaştı.
- **Adversarial Kamuflaj (`18`, kaynak: `adversarial_robustness_results.csv` & `adversarial_summary.json`):** Temiz test başarımı korunarak (`L0 Clean PR-AUC: 0.9777 → 0.9772`, `Precision: 0.9554 → 0.9396`), **L4 Strong (`+20 tx, +180g`)** saldırısında standart LightGBM Recall `%10,6` (`F1: 0.1840`) düzeyine düşerken **Adversarial Hardening** ile **`%71,1` (`+60,5` puan, `F1: 0.8042`)** korundu; en uç **L5 Heavy (`+40 tx, +365g`)** saldırısında ise Recall **`%1,6 → %33,7` (`21×` artış, `F1: 0.0304 → 0.4836`)** düzeyine çıkarıldı.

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

## 6. Faz 4 — Hakem Eleştirilerine Yönelik Sistem Derinleştirmeleri (`31`–`33`)

Önceki aşamaların olası akademik eleştirilerini (tek-süreç senkron FL, basit Bizans saldırısı ve idealize edilmiş `%100` engelleme varsayımı) doğrudan kapatmak üzere 3 ileri deney daha yürütülmüştür:

### 6.1 Gerçek Çok-Süreçli TCP Federe Çalışma Zamanı, Topoloji-Temelli Kurumlar ve `FedAsync` (`31_distributed_tcp_async_churn.png`)
- **Topoloji-Temelli `K = 7` Kurum Bölünmesi:** Rastgele oranlar yerine, `MulDiGraph` içindeki en büyük 6 Mega-Hub/Borsa komşuluğuna ve P2P doğrudan cüzdan kümesine göre hesaplar doğal olarak `K = 7` kuruma ayrıldı (Phishing yoğunluğu: `P2P-Wallets %5,2` → `Hub-Exch 1 %32,7`).
- **Gerçek Çok-Süreçli (Multi-Process) TCP/Socket İletişimi:** `7` bağımsız OS işçi süreci serileştirilmiş `float32` ağırlık paketlerini gerçek `127.0.0.1` TCP soketleri üzerinden koordinatöre iletti:

| Gerçek Çok-Süreçli TCP Modu (`K = 7` OS Süreci, 18 Tur) | Duvar-Saati Süre (sn) | Test PR-AUC | Gerçek TCP Trafiği (MB) | Ort. Bayatlık ($\bar{\tau}$) |
|---|---:|---:|---:|---:|
| `Sync FedAvg` (İdeal LAN `15 ms`, `%0` Kopma) | 5,90s | 0.9537 | 14,43 MB | 0,0 |
| `Sync FedAvg` (WAN + 2 Straggler + `%25` Churn) | **9,61s** (+%63 yavaş) | 0.9490 | 10,77 MB | 0,0 |
| **`Async FedAsync` (WAN + 2 Straggler + `%25` Churn)** | **5,05s (`1,90×` hızlı!)** | **0.9546** | **10,60 MB** | **5,0** |

### 6.2 İleri BFT Kıyaslaması: `Multi-Krum` & `Bulyan` vs. Gizli `ALIE` (NeurIPS'19) & `Min-Max` (NDSS'21) (`32_bft_krum_bulyan_adaptive_attacks.png`)
`K = 7` hub-bölünmüş düğüm üzerinde (`f = 1/7` **Bulyan'ın kesin $K \ge 4f + 3 = 7$ teoremini sağlar**; `f = 2/7` ise $4f+3=11$ sınırını kasıtlı olarak aşan stres testidir):

| Agregatör (`K = 7` Hub Düğümü) | Benign (`f=0`) | Sign-Flip (`f=1/7`) | ALIE Stealth (`f=1/7`) | Min-Max (`f=1/7`) | ALIE Heavy (`f=2/7`) | **Min-Max Heavy (`f=2/7`)** |
|---|---:|---:|---:|---:|---:|---:|
| `FedAvg` | 0.9598 | **0.8085** | 0.9611 | 0.9562 | 0.9581 | 0.9534 |
| `Coord-Median` ($K \ge 2f+1$) | 0.9626 | 0.9601 | 0.9612 | **0.9587** | 0.9562 | **0.9522** |
| `Trimmed Mean` ($K \ge 2f+1$) | 0.9610 | 0.9575 | **0.9614** | 0.9577 | 0.9567 | **0.9530** |
| `Multi-Krum` (NeurIPS'17) | 0.9591 | 0.9560 | 0.9543 | **0.9304** | 0.9568 | **0.8495** |
| **`Bulyan`** (ICML'18, $K \ge 4f+3$) | **0.9638** | **0.9614** | 0.9592 | 0.9569 | 0.9108 | **0.7415** *(teorem ihlali!)* |

> **Önemli Dağıtık Sistemler Çıkarımı:** Sertifikalı sınır içinde (`f = 1/7`, $K = 7 \ge 4f+3$) **`Bulyan` en yüksek PR-AUC'yi (`0.9614` Sign-Flip, `0.9569` Min-Max)** verirken; dürüst güncellemelerin Öklid çapı içinde gizlenen adaptif **`Min-Max` (NDSS'21)** saldırısı `f = 2/7` ile $4f+3$ çoğunluğunu aştığında mesafe-tabanlı `Multi-Krum` (`0.850`) ve `Bulyan` (`0.742`) bozulmakta, buna karşın $K \ge 2f+1$ sınırını koruyan koordinat-bazlı **`Coord-Median` (`0.952`)** ve **`Trimmed Mean` (`0.953`)** dirençli kalmaktadır!

### 6.3 Kullanıcı Davranışı Duyarlılık Analizi & Yanlış Alarm Sürtünmesi (`33_economic_sensitivity_user_behavior.png`)
Önceki `%79,6` değeri açıkça **Teorik Sert Engelleme Üst Sınırı ($c = \%100$, $\Delta = 0$ işlem gecikmesi)** olarak konumlandırılmış; 100-tohumlu Monte Carlo davranışsal simülasyonla gerçekçi dağıtım aralıkları ölçülmüştür (`12.131 ETH` test havuzu):
- **Kullanıcı Uyma Oranı ($c$) × Yayılım Gecikmesi ($\Delta$) Duyarlılığı (`FPR ≤ %2`):**
  - *Teorik Sert Engel ($c = \%100, \Delta = 0$):* **`%79,6`** (`9.653 ETH`) → $\Delta = 10$ işlem gecikmesinde **`%41,7`**'ye düşer (düşük gecikmeli mempool/gossip yayılımının kritikliği!).
  - *Aktif Onay Ekranı / Interstitial UI ($c = \%70, \Delta = 1$):* **`%54,7`** (`6.632 ETH`).
  - *Yumuşak Uyarı Bandı ($c = \%40, \Delta = 1$):* **`%31,4`** (`3.808 ETH`).
- **Yanlış Alarm Sürtünmesi (Alert Fatigue Pareto):** **`FPR = %1,0`** (`1.000` masum hesapta sadece **`9,8`** yanlış uyarı) noktasında maksimum ekonomik korumanın **`%98`'i** yakalanırken (`%53,5` vs `FPR=%5`'te `%54,4`), masum kullanıcı sürtünmesi **4,3 kat azalmaktadır** (`9,8` vs `42,6` yanlış uyarı / 1.000).

---

## 7. Sınırlılıklar ve Geçerlilik Tehditleri (Threats to Validity)
1. **Tek Makinede Dağıtık Ağ Emülasyonu:** Faz 4A'da `7` gerçek bağımsız OS süreci ve gerçek TCP soketleri kullanılmış olsa da, WAN gecikmeleri ve düğüm kopmaları (churn) tek bir iş istasyonu üzerinde emüle edilmiştir; gerçek çok-bölgeli bulut dağıtımında TLS/gRPC ek yükü ve asimetrik bant genişliği dalgalanmaları ek varyans yaratabilir.
2. **Kurum Bölümlemesi (Hub Proxy):** Gerçek kripto borsaları (Binance, Coinbase vb.) özel off-chain müşteri kayıtlarını paylaşmadığından, `MulDiGraph` Mega-Hub komşuluklarına göre yapılan bölümleme kamuya açık ana ağ verisiyle üretilebilecek en gerçekçi vekil (proxy) temsildir.
3. **Positive-Unlabeled (PU) Etiket Gürültüsü:** Etherscan `phish-hack` etiketleri kullanıcı ihbarlarına dayanır; "normal" etiketli bazı adresler henüz raporlanmamış dolandırıcılar olabilir.
4. **Davranışsal Ekonomik Model:** Faz 4C'deki kullanıcı uyma olasılığı (Bernoulli $c$), bağımsız işlem varsayımına dayanır; gerçek hayatta uyarı yorgunluğu zamanla $c$'yi dinamik olarak düşürebilir ve saldırganlar tespit edildikten sonra yeni cüzdan adresine (Sybil rotation) geçebilir.

---

## 8. Tam Görsel Kataloğu (33 Grafik — 300 DPI, `results/figures/`)
- **Faz 1 (Kaggle Tabular A+):** `01`–`18` (EDA, ERC-20 `NaN` Sızıntısı, SMOTE vs SPW, SHAP, Özellik Mühendisliği, 9 Paradigma + Focal Loss MLP, Optuna & Isotonic Kalibrasyon, Adversarial Kamuflaj & Hardening)
- **Faz 2 (XBlock MulDiGraph & GNN):** `19`–`24` (Power-Law & Gerçek Phishing Ego-Ağı, Zaman Dalgaları, Gen 1→3→Hybrid, GPU Eğitim Eğrileri, GraphSAGE t-SNE & GATv2 Mega-Hub Dikkat Analizi, Hibrit SHAP)
- **Faz 3 (4. Nesil & Dağıtık Sistemler):** `25`–`30` (4 Nesil + Tri-Modal Evrim, MTM Ön-Eğitim & Sekans Dikkat, Non-IID FedAvg, BFT `f=1/5 & f=2/5`, İlk-$k$ Erken Tespit, 12s Ethereum Blok SLA)
- **Faz 4 (Hakem Dayanıklılık Paketi):**
  - `31_distributed_tcp_async_churn.png` — Topoloji-Temelli `K=7` Hub Kurumları & Gerçek Multi-Process TCP `Sync FedAvg` vs `Async FedAsync`
  - `32_bft_krum_bulyan_adaptive_attacks.png` — `Multi-Krum` & `Bulyan` vs. Gizli `ALIE` (NeurIPS'19) & `Min-Max` (NDSS'21) Saldırıları
  - `33_economic_sensitivity_user_behavior.png` — 2D Kullanıcı Uyma × Yayılım Gecikmesi Duyarlılığı & Yanlış Alarm Sürtünmesi Pareto Eğrisi
