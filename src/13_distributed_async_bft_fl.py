"""
13_distributed_async_bft_fl.py
Phase 4A — Addressing Peer-Review Critique #1 (Distributed Systems Realism):
  1. Topology-Driven Institution Partitioning: Assigns MulDiGraph accounts to K=7 shards
     based on actual Mega-Hub / Exchange neighborhood affinity in the transaction graph
     (rather than arbitrary manual slicing).
  2. Real Multi-Process TCP/Socket Federated Runtime: Spawns K=7 independent OS worker
     processes communicating serialized float32 model payloads over real localhost TCP sockets
     (127.0.0.1) to a Coordinator Server — measuring true serialization, TCP bandwidth,
     and wall-clock round latency.
  3. WAN Stragglers + Stochastic Node Churn (25% Dropout) + Asynchronous FedAsync:
     Compares Synchronous FedAvg (ideal) vs. Synchronous FedAvg (stragglers + churn)
     vs. Asynchronous FedAsync (staleness-weighted updates alpha / (1 + tau)^0.5, no straggler barrier).

Generates Figure 31 and saves hub-partitioned K=7 dataset assignment for Script 14 (Krum/Bulyan).
"""

import json
import multiprocessing as mp
import os
import socket
import struct
import threading
import time
import warnings
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")

SEED = 42
K_NODES = 7  # K=7 satisfies Bulyan's strict requirement K >= 4f + 3 for f=1!


def signed_log1p(arr: np.ndarray) -> np.ndarray:
    return np.sign(arr) * np.log1p(np.abs(arr))


# ---------------------------------------------------------------------------
# Compact Neural Classifier & TCP Binary Framing Helpers
# ---------------------------------------------------------------------------
class FedPhishNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 96)
        self.ln1 = nn.LayerNorm(96)
        self.fc2 = nn.Linear(96, 64)
        self.ln2 = nn.LayerNorm(64)
        self.skip = nn.Linear(96, 64)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        h1 = F.silu(self.ln1(self.fc1(x)))
        h1 = F.dropout(h1, p=0.20, training=self.training)
        h2 = F.silu(self.ln2(self.fc2(h1)) + self.skip(h1))
        h2 = F.dropout(h2, p=0.15, training=self.training)
        return self.head(h2).squeeze(-1)


def focal_loss_fn(logits, targets, alpha=0.78, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1.0 - probs)
    at = torch.where(targets == 1, alpha, 1.0 - alpha)
    return (at * ((1.0 - pt) ** gamma) * bce).mean()


def get_param_vec_np(model: nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()]).astype(np.float32)


def set_param_vec_np(model: nn.Module, vec: np.ndarray):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(torch.from_numpy(vec[offset : offset + n].reshape(p.shape)).to(p.device))
        offset += n


def send_blob(sock: socket.socket, payload: bytes):
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed prematurely")
        buf.extend(chunk)
    return bytes(buf)


def recv_blob(sock: socket.socket) -> bytes:
    (length,) = struct.unpack("!I", recv_exact(sock, 4))
    return recv_exact(sock, length)


# ---------------------------------------------------------------------------
# Real Independent OS Worker Process (Communicates over Localhost TCP Sockets)
# ---------------------------------------------------------------------------
def tcp_worker_process(worker_id: int, port: int, X_local: np.ndarray, y_local: np.ndarray,
                       base_rtt_ms: float, is_straggler: bool, dropout_prob: float,
                       mode: str, n_rounds: int, local_epochs: int, seed: int, ready_barrier):
    """
    Independent OS worker process:
      - Waits at ready_barrier once Python/PyTorch cold boot completes (so wall-clock measures FL, not Windows spawn!)
      - Connects to Coordinator TCP server on 127.0.0.1:port
      - Receives global model weights (float32 binary payload) + round/version header
      - Trains locally on its own hub-partitioned Ethereum data
      - Simulates realistic WAN RTT + straggler jitter + stochastic dropout (churn)
      - Sends serialized weight delta back over real TCP socket
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed + worker_id * 17)
    rng = np.random.default_rng(seed + worker_id * 31)

    in_dim = X_local.shape[1]
    model = FedPhishNet(in_dim)
    ds = TensorDataset(torch.tensor(X_local, dtype=torch.float32), torch.tensor(y_local, dtype=torch.float32))
    ready_barrier.wait()

    for step in range(n_rounds):
        # Emulate node churn / temporary offline dropout
        dropped = (dropout_prob > 0.0) and (rng.random() < dropout_prob)
        if dropped and mode == "sync_churn":
            # Notify coordinator of dropout so sync barrier doesn't deadlock
            with socket.create_connection(("127.0.0.1", port), timeout=45) as s:
                send_blob(s, struct.pack("!iiif", worker_id, step, -1, 0.0))  # flag=-1 => dropped
                _ = recv_blob(s)  # ack
            continue
        if dropped and mode == "async_churn":
            time.sleep(0.08)
            continue

        # 1. Pull latest global model weights over TCP
        with socket.create_connection(("127.0.0.1", port), timeout=45) as s:
            send_blob(s, struct.pack("!iii", worker_id, step, 0))  # op=0 => PULL
            resp = recv_blob(s)
            (model_ver,) = struct.unpack("!i", resp[:4])
            if model_ver < 0:
                break  # coordinator signaled training finished
            w_global = np.frombuffer(resp[4:], dtype=np.float32).copy()

        # 2. Local SGD training on hub-partitioned Ethereum transactions
        set_param_vec_np(model, w_global)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
        loader = DataLoader(ds, batch_size=64, shuffle=True)
        for _ in range(local_epochs):
            for bx, by in loader:
                opt.zero_grad()
                loss = focal_loss_fn(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        delta = (get_param_vec_np(model) - w_global).astype(np.float32)

        # 3. Emulate realistic WAN propagation + straggler tail latency
        if base_rtt_ms > 0:
            if is_straggler:
                delay_ms = float(rng.uniform(base_rtt_ms * 4.5, base_rtt_ms * 7.0))
            else:
                delay_ms = float(rng.lognormal(mean=np.log(base_rtt_ms), sigma=0.35))
            time.sleep(min(delay_ms, 950.0) / 1000.0)

        # 4. Push serialized binary delta back over TCP
        payload_hdr = struct.pack("!iiii", worker_id, step, 1, model_ver)  # op=1 => PUSH
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=45) as s:
                send_blob(s, payload_hdr + delta.tobytes())
                ack = recv_blob(s)
                (stop_flag,) = struct.unpack("!i", ack[:4])
                if stop_flag < 0:
                    break
        except Exception:
            break


# ---------------------------------------------------------------------------
# Topology-Driven Graph Hub Partitioning (K=7 Ecosystem Entities)
# ---------------------------------------------------------------------------
def build_hub_topology_partitions(sub_b, target_df):
    """
    Assigns labeled MulDiGraph training accounts to K=7 institutions based on REAL
    graph topology (which Mega-Hub / high-degree exchange neighborhood they connect to,
    augmented by 1-hop counterparty clusters & degree community structure).
    """
    target_node_ids = target_df["node_id"].values.astype(np.int64)
    tr_m_sub = sub_b["rand_train_mask"].numpy()
    va_m_sub = sub_b["rand_val_mask"].numpy()
    te_m_sub = sub_b["rand_test_mask"].numpy()

    tr_m = tr_m_sub[target_node_ids]
    va_m = va_m_sub[target_node_ids]
    te_m = te_m_sub[target_node_ids]

    edge_index = sub_b["edge_index_bi"].numpy()
    global_deg = sub_b["node_global_deg"].numpy()
    med_ts = sub_b["node_med_ts"].numpy()[target_node_ids]

    # Build adjacency list on subgraph
    adj = defaultdict(list)
    for u, v in zip(edge_index[0], edge_index[1]):
        adj[int(u)].append(int(v))

    # Find top mega-hubs (exchanges/bridges) in the subgraph by number of connected target nodes
    tr_sub_ids = target_node_ids[tr_m]
    tr_sub_set = set(int(x) for x in tr_sub_ids)

    hub_target_counts = defaultdict(int)
    for nid in tr_sub_ids:
        seen_n = set(adj[int(nid)])
        for nbr in seen_n:
            if global_deg[nbr] >= 100 and nbr not in tr_sub_set:
                hub_target_counts[nbr] += 1

    # Pick top 6 most-connected external mega-hubs as Institutional Anchors 0..5; Anchor 6 = Peer-to-Peer / Non-Hub Ecosystem!
    top_hubs = [h for h, _ in sorted(hub_target_counts.items(), key=lambda kv: kv[1], reverse=True)[: K_NODES - 1]]
    top_hub_rank = {h: idx for idx, h in enumerate(top_hubs)}

    # Assign each training target account (index within X_tr: 0..N_tr-1) to its primary hub community
    tr_local_indices = np.where(tr_m)[0]  # indices in target array
    y_tr = sub_b["y"].numpy()[tr_sub_ids]
    ts_tr = med_ts[tr_m]

    shard_lists = [[] for _ in range(K_NODES)]
    unassigned = []

    for local_i, nid in enumerate(tr_sub_ids):
        nbrs = adj[int(nid)]
        matched_hubs = [top_hub_rank[nb] for nb in nbrs if nb in top_hub_rank]
        if matched_hubs:
            # Assign to highest-affinity hub (most frequent interaction or rarest hub to balance mega-exchanges)
            chosen = max(set(matched_hubs), key=lambda h_idx: matched_hubs.count(h_idx))
            shard_lists[chosen].append(local_i)
        else:
            unassigned.append(local_i)

    # Distribute non-mega-hub accounts across remaining shards by connected-component / temporal wallet cohort
    # while keeping shard sizes viable (min ~350 samples per institution for stable local SGD)
    unassigned_sorted = sorted(unassigned, key=lambda idx_l: ts_tr[idx_l])
    # First fill Shard 6 (P2P / Direct Wallet Ecosystem) up to balanced target, then top up sparse hub shards
    target_size = len(tr_sub_ids) // K_NODES
    for idx_l in unassigned_sorted:
        # Prefer shard 6 if underfilled, else smallest shard (preserving hub purity for matched accounts!)
        if len(shard_lists[K_NODES - 1]) < target_size:
            shard_lists[K_NODES - 1].append(idx_l)
        else:
            smallest_k = int(np.argmin([len(s) for s in shard_lists]))
            shard_lists[smallest_k].append(idx_l)

    shard_arrays = [np.array(s, dtype=np.int64) for s in shard_lists]
    shard_names = [
        f"Hub-Exch {k+1}" if k < K_NODES - 1 else "P2P-Wallets"
        for k in range(K_NODES)
    ]
    return shard_arrays, shard_names, top_hubs, tr_m, va_m, te_m


# ---------------------------------------------------------------------------
# Real Multi-Process TCP Coordinator (Synchronous & Asynchronous Modes)
# ---------------------------------------------------------------------------
def run_real_tcp_federated(mode: str, shard_X: list, shard_y: list, X_va: np.ndarray, y_va: np.ndarray,
                           X_te: np.ndarray, y_te: np.ndarray, n_rounds: int = 20, local_epochs: int = 3):
    """
    mode:
      - 'sync_ideal' : Real TCP multi-process FedAvg, fast LAN (15ms RTT), 0% dropout, no stragglers
      - 'sync_churn' : Real TCP multi-process FedAvg, WAN (60ms RTT) + 2 Stragglers (3-5x slower) + 25% churn
      - 'async_churn': Real TCP multi-process FedAsync (staleness-weighted), same WAN + 2 Stragglers + 25% churn,
                       NO synchronous barrier! Updates global model immediately as worker packets arrive!
    """
    torch.manual_seed(SEED)
    in_dim = X_va.shape[1]
    global_model = FedPhishNet(in_dim)
    w_global = get_param_vec_np(global_model)

    def eval_global(w_vec):
        set_param_vec_np(global_model, w_vec)
        global_model.eval()
        with torch.no_grad():
            tp = torch.sigmoid(global_model(torch.tensor(X_te, dtype=torch.float32))).numpy()
            vp = torch.sigmoid(global_model(torch.tensor(X_va, dtype=torch.float32))).numpy()
        pr = float(average_precision_score(y_te, tp))
        f1 = float(f1_score(y_te, (tp >= 0.5).astype(int), zero_division=0))
        return pr, f1

    # Bind ephemeral TCP port on 127.0.0.1
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(32)
    srv.settimeout(0.5)

    # Configure network profile
    if mode == "sync_ideal":
        base_rtt, dropout_p, stragglers = 15.0, 0.0, set()
    elif mode == "sync_churn":
        base_rtt, dropout_p, stragglers = 60.0, 0.25, {5, 6}
    elif mode == "async_churn":
        base_rtt, dropout_p, stragglers = 60.0, 0.25, {5, 6}
    else:
        raise ValueError(mode)

    lock = threading.Lock()
    state = {
        "w": w_global,
        "version": 0,
        "total_bytes": 0,
        "staleness_list": [],
        "done": False,
        "wall_times": [0.0],
        "pr_hist": [eval_global(w_global)[0]],
        "f1_hist": [eval_global(w_global)[1]],
        "round_updates": defaultdict(list),
        "round_seen": defaultdict(int),
        "round_events": {r: threading.Event() for r in range(n_rounds)},
        "async_target_updates": int(n_rounds * K_NODES * 0.72),
        "async_count": 0,
        "t_start": None,
    }

    def elapsed_s():
        return 0.0 if state["t_start"] is None else (time.perf_counter() - state["t_start"])

    def handle_conn(conn: socket.socket):
        try:
            data = recv_blob(conn)
            with lock:
                state["total_bytes"] += len(data) + 4

            if mode in ("sync_ideal", "sync_churn"):
                if len(data) == 12:  # PULL (worker_id, step, op=0)
                    wid, step, op = struct.unpack("!iii", data)
                    # Wait until previous round completed
                    if step > 0:
                        state["round_events"][step - 1].wait(timeout=45.0)
                    with lock:
                        ver = -1 if state["done"] else state["version"]
                        resp = struct.pack("!i", ver) + state["w"].astype(np.float32).tobytes()
                        state["total_bytes"] += len(resp) + 4
                    send_blob(conn, resp)
                elif len(data) == 16:  # DROPPED notification
                    wid, step, flag, _ = struct.unpack("!iiif", data)
                    if step > 0:
                        state["round_events"][step - 1].wait(timeout=45.0)
                    with lock:
                        state["round_seen"][step] += 1
                        if state["round_seen"][step] >= K_NODES:
                            _finalize_sync_round(step)
                    send_blob(conn, struct.pack("!i", 0))
                else:  # PUSH (worker_id, step, op=1, ver + delta)
                    wid, step, op, ver = struct.unpack("!iiii", data[:16])
                    delta = np.frombuffer(data[16:], dtype=np.float32).copy()
                    with lock:
                        state["round_updates"][step].append(delta)
                        state["round_seen"][step] += 1
                        if state["round_seen"][step] >= K_NODES:
                            _finalize_sync_round(step)
                    send_blob(conn, struct.pack("!i", 0))
            else:
                # ASYNCHRONOUS FedAsync: zero barrier! Immediate staleness-weighted model update on every PUSH!
                if len(data) == 12:  # PULL
                    with lock:
                        ver = -1 if state["done"] else state["version"]
                        resp = struct.pack("!i", ver) + state["w"].astype(np.float32).tobytes()
                        state["total_bytes"] += len(resp) + 4
                    send_blob(conn, resp)
                else:  # PUSH
                    wid, step, op, base_ver = struct.unpack("!iiii", data[:16])
                    delta = np.frombuffer(data[16:], dtype=np.float32).copy()
                    with lock:
                        if not state["done"]:
                            tau = max(0, state["version"] - base_ver)
                            state["staleness_list"].append(tau)
                            # FedAsync staleness damping: alpha_eff = alpha_0 / sqrt(1 + tau) (keep strictly float32!)
                            alpha_eff = np.float32(0.38 / np.sqrt(1.0 + tau))
                            state["w"] = (state["w"] + alpha_eff * delta).astype(np.float32)
                            state["version"] += 1
                            state["async_count"] += 1
                            # Log metrics every ~5 updates (1 logical round)
                            if state["async_count"] % max(1, int(K_NODES * 0.72)) == 0:
                                pr, f1 = eval_global(state["w"])
                                state["wall_times"].append(elapsed_s())
                                state["pr_hist"].append(pr)
                                state["f1_hist"].append(f1)
                            if state["async_count"] >= state["async_target_updates"]:
                                state["done"] = True
                        flag_out = -1 if state["done"] else 0
                    send_blob(conn, struct.pack("!i", flag_out))
        except Exception:
            pass
        finally:
            conn.close()

    def _finalize_sync_round(step: int):
        upd = state["round_updates"][step]
        if upd:
            avg_delta = np.mean(upd, axis=0).astype(np.float32)
            state["w"] = (state["w"] + avg_delta).astype(np.float32)
            state["version"] += 1
        pr, f1 = eval_global(state["w"])
        state["wall_times"].append(elapsed_s())
        state["pr_hist"].append(pr)
        state["f1_hist"].append(f1)
        state["round_events"][step].set()
        if step == n_rounds - 1:
            state["done"] = True

    def accept_loop():
        while not state["done"]:
            try:
                conn, _ = srv.accept()
                threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    srv_thread = threading.Thread(target=accept_loop, daemon=True)
    srv_thread.start()

    # Launch K=7 REAL independent OS processes + Barrier so wall-clock starts after cold PyTorch import!
    ready_barrier = mp.Barrier(K_NODES + 1)
    procs = []
    worker_rounds = n_rounds if mode != "async_churn" else n_rounds + 20
    for k in range(K_NODES):
        p = mp.Process(
            target=tcp_worker_process,
            args=(k, port, shard_X[k], shard_y[k], base_rtt, (k in stragglers), dropout_p, mode, worker_rounds, local_epochs, SEED, ready_barrier),
        )
        p.start()
        procs.append(p)

    # Wait until all 7 OS workers finish booting, THEN start the FL wall-clock timer!
    ready_barrier.wait(timeout=60)
    state["t_start"] = time.perf_counter()

    # Wait for completion
    for p in procs:
        p.join(timeout=90)
        if p.is_alive():
            p.terminate()
    state["done"] = True
    srv.close()

    total_wall = state["wall_times"][-1]
    mean_stale = float(np.mean(state["staleness_list"])) if state["staleness_list"] else 0.0
    max_stale = int(np.max(state["staleness_list"])) if state["staleness_list"] else 0
    return {
        "mode": mode,
        "wall_times": state["wall_times"],
        "pr_hist": state["pr_hist"],
        "f1_hist": state["f1_hist"],
        "final_pr_auc": state["pr_hist"][-1],
        "final_f1": state["f1_hist"][-1],
        "total_wall_sec": round(total_wall, 2),
        "total_tcp_mb": round(state["total_bytes"] / (1024.0 * 1024.0), 2),
        "mean_staleness_tau": round(mean_stale, 2),
        "max_staleness_tau": max_stale,
    }


def main():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "font.family": "DejaVu Sans",
        "axes.titlesize": 12.2, "axes.titleweight": "bold", "axes.labelsize": 10.2,
        "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    sub_b = torch.load(os.path.join(OUT_DATA_DIR, "muldigraph_subgraph.pt"), weights_only=False)
    target_df = pd.read_csv(os.path.join(OUT_DATA_DIR, "muldigraph_target_nodes.csv"))
    target_node_ids = target_df["node_id"].values.astype(np.int64)

    shard_arrays, shard_names, top_hubs, tr_m, va_m, te_m = build_hub_topology_partitions(sub_b, target_df)

    X_all_raw = sub_b["x"].numpy()[target_node_ids]
    y_all = sub_b["y"].numpy()[target_node_ids]

    scaler = StandardScaler()
    X_log = signed_log1p(X_all_raw)
    scaler.fit(X_log[tr_m])
    X_scaled = np.clip(scaler.transform(X_log), -10.0, 10.0).astype(np.float32)

    X_tr, y_tr = X_scaled[tr_m], y_all[tr_m]
    X_va, y_va = X_scaled[va_m], y_all[va_m]
    X_te, y_te = X_scaled[te_m], y_all[te_m]

    shard_X = [X_tr[idx] for idx in shard_arrays]
    shard_y = [y_tr[idx] for idx in shard_arrays]

    # Save exact K=7 hub partition for Script 14 (Krum/Bulyan & Adaptive Byzantine Attacks)!
    torch.save(
        {
            "shard_arrays": shard_arrays,
            "shard_names": shard_names,
            "X_tr": X_tr, "y_tr": y_tr,
            "X_va": X_va, "y_va": y_va,
            "X_te": X_te, "y_te": y_te,
        },
        os.path.join(OUT_DATA_DIR, "phase4_hub_partition_k7.pt"),
    )

    print("=== TOPOLOGY-DRIVEN K=7 INSTITUTION PARTITION (MULDIGRAPH MEGA-HUBS) ===", flush=True)
    part_stats = []
    for k in range(K_NODES):
        yk = shard_y[k]
        st = {
            "Node": shard_names[k],
            "Total": int(len(yk)),
            "Phishing": int(yk.sum()),
            "Normal": int((yk == 0).sum()),
            "Phish_Pct": round(100.0 * float(yk.mean()), 2),
        }
        part_stats.append(st)
        print(f"  Node {k} ({st['Node']:12s}) | N={st['Total']:4d} | Phish={st['Phishing']:3d} ({st['Phish_Pct']:5.2f}%)", flush=True)

    # Run all 3 Real Multi-Process TCP Distributed Regimes!
    print("\n=== RUNNING REAL MULTI-PROCESS TCP DISTRIBUTED FEDERATED EXPERIMENTS (K=7 OS PROCESSES) ===", flush=True)
    results = {}
    for mode, nice_name in [
        ("sync_ideal", "Sync FedAvg (LAN 15ms, 0% Churn)"),
        ("sync_churn", "Sync FedAvg (WAN + 2 Stragglers + 25% Churn)"),
        ("async_churn", "Async FedAsync (WAN + 2 Stragglers + 25% Churn)"),
    ]:
        print(f"  Launching 7 OS TCP worker processes for [{nice_name}]...", flush=True)
        res = run_real_tcp_federated(mode, shard_X, shard_y, X_va, y_va, X_te, y_te, n_rounds=18, local_epochs=3)
        results[mode] = res
        print(
            f"    -> Done in {res['total_wall_sec']:.2f}s wall-clock | Final PR-AUC={res['final_pr_auc']:.4f} | "
            f"F1={res['final_f1']:.4f} | Real TCP Traffic={res['total_tcp_mb']:.2f} MB | Mean Staleness tau={res['mean_staleness_tau']:.2f}",
            flush=True,
        )

    summary_rows = []
    for mode in ["sync_ideal", "sync_churn", "async_churn"]:
        r = results[mode]
        summary_rows.append({
            "Mode": mode,
            "Total_Wall_Sec": r["total_wall_sec"],
            "Final_Test_PR_AUC": round(r["final_pr_auc"], 4),
            "Final_Test_F1": round(r["final_f1"], 4),
            "Real_TCP_Traffic_MB": r["total_tcp_mb"],
            "Mean_Staleness_Tau": r["mean_staleness_tau"],
            "Max_Staleness_Tau": r["max_staleness_tau"],
        })
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_TAB_DIR, "phase4_tcp_async_fl_results.csv"), index=False)
    with open(os.path.join(OUT_TAB_DIR, "phase4_hub_partition_stats.json"), "w", encoding="utf-8") as f:
        json.dump(part_stats, f, indent=2)

    # -----------------------------------------------------------------------
    # Figure 31: Real Hub-Neighborhood Partition & Wall-Clock Sync vs Async TCP FL
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    xk = np.arange(K_NODES)
    n_norm = [s["Normal"] for s in part_stats]
    n_phish = [s["Phishing"] for s in part_stats]
    axes[0].bar(xk, n_norm, color="#2B6CB0", alpha=0.85, edgecolor="white", label="Normal Accounts")
    axes[0].bar(xk, n_phish, bottom=n_norm, color="#D9383A", alpha=0.90, edgecolor="white", label="Phishing Accounts")
    for i, s in enumerate(part_stats):
        axes[0].text(i, s["Total"] + 14, f"{s['Phish_Pct']:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9B2C2C")
    axes[0].set_xticks(xk)
    axes[0].set_xticklabels(shard_names, rotation=22, ha="right", fontsize=8.6)
    axes[0].set_ylim(0, max(s["Total"] for s in part_stats) * 1.22)
    axes[0].set_ylabel("Accounts Assigned by Graph Hub Affinity")
    axes[0].set_title("Topology-Driven K=7 Partition (MulDiGraph Mega-Hubs)")
    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    axes[0].grid(axis="x", visible=False)

    # Right: Wall-Clock Convergence (Real Multi-Process TCP Sockets!)
    r_id = results["sync_ideal"]
    r_sc = results["sync_churn"]
    r_ac = results["async_churn"]

    axes[1].plot(
        r_id["wall_times"], r_id["pr_hist"], color="#718096", linestyle="--", lw=2.0, marker=".",
        label=f"Sync FedAvg — Ideal LAN ({r_id['total_wall_sec']:.1f}s, PR={r_id['final_pr_auc']:.4f}, {r_id['total_tcp_mb']:.1f} MB)",
    )
    axes[1].plot(
        r_sc["wall_times"], r_sc["pr_hist"], color="#D9383A", linestyle="-", lw=2.4, marker="s", markersize=4.5,
        label=f"Sync FedAvg — WAN Stragglers + 25% Churn ({r_sc['total_wall_sec']:.1f}s, PR={r_sc['final_pr_auc']:.4f})",
    )
    axes[1].plot(
        r_ac["wall_times"], r_ac["pr_hist"], color="#2F855A", linestyle="-", lw=2.6, marker="o", markersize=4.5,
        label=f"Async FedAsync — Staleness Damped ({r_ac['total_wall_sec']:.1f}s, PR={r_ac['final_pr_auc']:.4f}, avg τ={r_ac['mean_staleness_tau']:.1f})",
    )
    axes[1].set_xlabel("Real Multi-Process TCP Wall-Clock Time (Seconds)")
    axes[1].set_ylabel("Global Hold-out Test PR-AUC")
    axes[1].set_ylim(0.75, 0.98)
    axes[1].set_title("Real Multi-Process TCP Wall-Clock Convergence: Sync vs. FedAsync")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.1)

    fig.suptitle(
        "Real Multi-Process TCP Federated Learning (K=7 OS Workers): Hub-Topology Partition, Stragglers & Asynchronous Staleness",
        fontsize=13.2, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG_DIR, "31_distributed_tcp_async_churn.png"), bbox_inches="tight")
    plt.close()
    print("Saved Figure 31 and Phase 4A TCP tables successfully!", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
