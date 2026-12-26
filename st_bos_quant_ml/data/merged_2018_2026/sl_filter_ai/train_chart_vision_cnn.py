"""
Chart-Vision 2D-CNN (Multi-Timeframe M15+1H+4H) + Multimodal Fusion với PA-A trên RTX 3050 Ti GPU!

Dựa trên kiến trúc (Re-)Imag(in)ing Price Trends (Jiang-Kelly-Xiu) nâng cấp đa khung cho K6-E5:
  - Input: Ảnh 2D thật (3, 64, 64) từ chart_vision_3tf_64x64.npy (31,893 lệnh thật 2018-2026)
  - FP16 Mixed Precision trên RTX 3050 Ti (~450MB VRAM / 4GB VRAM)
  - Multi-Task Head: Fast/DOA SL Trap + Full SL + Huber Expected R + Super-Win Guardrail
  - Strict Expanding Walk-Forward OOS 2020..2026:
      So sánh trực tiếp: BASE vs PA-A Only vs Chart-Vision Only vs MULTIMODAL (PA-A + Vision)!
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"
IMG_NPY = SL_AI_DIR / "chart_vision_3tf_64x64.npy"
OOS_VISION_PQ = SL_AI_DIR / "chart_vision_oos_preds.parquet"
MODEL_OUT = SL_AI_DIR / "chart_vision_cnn_v1.pt"
REPORT_OUT = SL_AI_DIR / "chart_vision_multimodal_report.json"

sys.path.insert(0, str(SL_AI_DIR))
from train_ml_v4_final import load_top40

BOT_16 = {
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT",
    "XRP/USDT", "ADA/USDT", "DOGE/USDT", "LINK/USDT",
    "DOT/USDT", "UNI/USDT", "AVAX/USDT", "BCH/USDT",
    "LTC/USDT", "NEAR/USDT", "PEPE/USDT", "TRX/USDT",
}


class ChartDataset(Dataset):
    def __init__(self, imgs: np.ndarray, idxs: np.ndarray, y_doa: np.ndarray, y_sl: np.ndarray, y_r: np.ndarray, y_sup: np.ndarray, w: np.ndarray, augment: bool = False):
        self.imgs = imgs
        self.idxs = idxs
        self.y_doa = y_doa
        self.y_sl = y_sl
        self.y_r = y_r
        self.y_sup = y_sup
        self.w = w
        self.augment = augment

    def __len__(self) -> int:
        return len(self.idxs)

    def __getitem__(self, i: int):
        idx = int(self.idxs[i])
        x = torch.from_numpy(self.imgs[idx].astype(np.float32) / 255.0)
        if self.augment:
            # Mild brightness jitter & slight horizontal shift (never flip vertically!)
            if torch.rand(1).item() < 0.5:
                x = torch.clamp(x * (0.9 + 0.2 * torch.rand(1).item()), 0.0, 1.0)
            if torch.rand(1).item() < 0.4:
                shift = int(torch.randint(-2, 3, (1,)).item())
                if shift != 0:
                    x = torch.roll(x, shifts=shift, dims=2)
        return (
            x,
            torch.tensor(self.y_doa[idx], dtype=torch.float32),
            torch.tensor(self.y_sl[idx], dtype=torch.float32),
            torch.tensor(self.y_r[idx], dtype=torch.float32),
            torch.tensor(self.y_sup[idx], dtype=torch.float32),
            torch.tensor(self.w[idx], dtype=torch.float32),
        )


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, max(ch // r, 8)),
            nn.SiLU(inplace=True),
            nn.Linear(max(ch // r, 8), ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: tuple[int, int] = (3, 3), drop: float = 0.12):
        super().__init__()
        pad = (k[0] // 2, k[1] // 2)
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=k, padding=pad, bias=False),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.1, inplace=True),
            SEBlock(cout),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(drop),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=1, bias=False),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class ChartVisionNet2D(nn.Module):
    """Multi-Timeframe (M15+1H+4H) Candlestick 2D-CNN with Elongated Financial Kernels & Dual Pooling."""
    def __init__(self):
        super().__init__()
        # Stage 1 uses vertical candlestick kernel (5x3) to capture wicks & bodies cleanly
        self.b1 = ConvBlock(3, 32, k=(5, 3), drop=0.10)      # 64 -> 32
        self.b2 = ConvBlock(32, 64, k=(5, 3), drop=0.12)     # 32 -> 16
        self.b3 = ConvBlock(64, 128, k=(3, 3), drop=0.15)    # 16 -> 8
        self.b4 = ConvBlock(128, 192, k=(3, 3), drop=0.18)   # 8 -> 4
        self.head = nn.Sequential(
            nn.Linear(192 * 2, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(128, 4),  # [logit_doa, logit_sl, pred_r, logit_sup]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b4(self.b3(self.b2(self.b1(x))))
        avg_p = F.adaptive_avg_pool2d(h, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(h, 1).flatten(1)
        return self.head(torch.cat([avg_p, max_p], dim=1))


def train_one_fold(
    imgs: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_doa: np.ndarray,
    y_sl: np.ndarray,
    y_r: np.ndarray,
    y_sup: np.ndarray,
    w_all: np.ndarray,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 128,
) -> tuple[ChartVisionNet2D, float]:
    torch.manual_seed(42)
    np.random.seed(42)

    ds_tr = ChartDataset(imgs, tr_idx, y_doa, y_sl, y_r, y_sup, w_all, augment=True)
    ds_va = ChartDataset(imgs, va_idx, y_doa, y_sl, y_r, y_sup, w_all, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = ChartVisionNet2D().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_auc = -1.0
    best_state = None
    patience = 5
    bad = 0

    for ep in range(epochs):
        model.train()
        for xb, yd, ys, yr_b, yu, wb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yd, ys, yr_b, yu, wb = (t.to(device, non_blocking=True) for t in (yd, ys, yr_b, yu, wb))
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(xb)
                l_doa = (F.binary_cross_entropy_with_logits(out[:, 0], yd, reduction="none") * wb).mean()
                l_sl = (F.binary_cross_entropy_with_logits(out[:, 1], ys, reduction="none") * wb).mean()
                l_r = (F.smooth_l1_loss(out[:, 2], yr_b, beta=1.2, reduction="none") * wb).mean()
                l_sup = (F.binary_cross_entropy_with_logits(out[:, 3], yu, reduction="none") * wb).mean()
                loss = 1.0 * l_doa + 0.8 * l_sl + 0.35 * l_r + 0.4 * l_sup
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        # Validate
        vp = predict_fold(model, imgs, va_idx, device)
        auc_d = roc_auc_score(y_doa[va_idx], vp[:, 0]) if len(np.unique(y_doa[va_idx])) > 1 else 0.5
        auc_s = roc_auc_score(y_sl[va_idx], vp[:, 1]) if len(np.unique(y_sl[va_idx])) > 1 else 0.5
        score_va = 0.55 * auc_d + 0.45 * auc_s
        if score_va > best_auc:
            best_auc = score_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_auc


@torch.no_grad()
def predict_fold(model: ChartVisionNet2D, imgs: np.ndarray, idxs: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    out_list = []
    bs = 256
    for s in range(0, len(idxs), bs):
        batch_i = idxs[s : s + bs]
        xb = torch.from_numpy(imgs[batch_i].astype(np.float32) / 255.0).to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            logits = model(xb)
        p_doa = torch.sigmoid(logits[:, 0])
        p_sl = torch.sigmoid(logits[:, 1])
        pred_r = logits[:, 2]
        p_sup = torch.sigmoid(logits[:, 3])
        out_list.append(torch.stack([p_doa, p_sl, pred_r, p_sup], dim=1).float().cpu().numpy())
    return np.vstack(out_list)


def calc_metrics(r: np.ndarray, et: np.ndarray, ts: np.ndarray) -> dict:
    n = len(r)
    if n == 0:
        return {"n": 0, "wr": 0.0, "sl": 0.0, "net_r": 0.0, "exp": 0.0, "pf": 0.0, "dd": 0.0, "rec": 0.0, "sh": 0.0}
    net_r = float(r.sum())
    gp = float(r[r > 0].sum())
    gl = float(np.abs(r[r < 0].sum()))
    pf = gp / gl if gl > 0 else 99.9
    eq = np.cumsum(r)
    pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = float(np.max(pk - eq))
    rec = net_r / dd if dd > 0 else 99.9
    s = pd.Series(r, index=pd.to_datetime(ts, unit="ms")).resample("1D").sum()
    sh = float((s.mean() / s.std()) * np.sqrt(365)) if s.std() > 0 else 0.0
    return {
        "n": n, "wr": round(float((r > 0).mean() * 100), 2),
        "sl": round(float((et == "sl").mean() * 100), 1),
        "net_r": round(net_r, 1), "exp": round(net_r / n, 3),
        "pf": round(pf, 3), "dd": round(dd, 1), "rec": round(rec, 2), "sh": round(sh, 2),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 108)
    print(f" CHART-VISION 2D-CNN (M15+1H+4H) + MULTIMODAL FUSION | Device: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")
    print("=" * 108, flush=True)

    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    imgs = np.load(IMG_NPY, mmap_mode="r")
    top40 = load_top40(df)
    n = len(df)

    y_doa = ((df["exit_type"] == "sl") & (df["max_r"] < 0.45)).to_numpy(dtype=np.float32)
    y_sl = df["is_sl_nham"].to_numpy(dtype=np.float32)
    y_r = np.clip(df["net_r"].to_numpy(dtype=np.float32), -1.5, 5.0)
    y_sup = df["is_super_win"].to_numpy(dtype=np.float32)
    syms = df["symbol"].to_numpy()
    w_liq = np.where(np.isin(syms, list(BOT_16)), 1.4, np.where(np.isin(syms, list(top40)), 1.2, 0.85)).astype(np.float32)

    # [1/3] Strict Expanding Walk-Forward 2020..2026 on GPU
    oos_vis = np.full((n, 4), np.nan, dtype=np.float64)
    val_vis_util: dict[int, np.ndarray] = {}
    val_vis_psup: dict[int, np.ndarray] = {}
    wf_aucs = {}

    for yr in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        tr_idx = np.where(df["year"].to_numpy() <= yr - 2)[0]
        va_idx = np.where(df["year"].to_numpy() == yr - 1)[0]
        te_idx = np.where(df["year"].to_numpy() == yr)[0]
        if len(tr_idx) < 200 or len(va_idx) < 100 or len(te_idx) == 0:
            continue

        yr_arr = df["year"].to_numpy(dtype=np.float32)
        w_fold = w_liq * np.exp(-np.log(2.0) * np.maximum(float(yr - 2) - yr_arr, 0.0) / 3.0).astype(np.float32)

        t_f = time.time()
        model, val_auc = train_one_fold(imgs, tr_idx, va_idx, y_doa, y_sl, y_r, y_sup, w_fold, device, epochs=18, batch_size=128)
        vp = predict_fold(model, imgs, va_idx, device)
        tp = predict_fold(model, imgs, te_idx, device)

        oos_vis[te_idx] = tp
        val_vis_util[yr] = vp[:, 2] + 1.10 * vp[:, 3] - 0.85 * vp[:, 0] - 0.45 * vp[:, 1]
        val_vis_psup[yr] = vp[:, 3]

        auc_d = roc_auc_score(y_doa[te_idx], tp[:, 0])
        auc_s = roc_auc_score(y_sl[te_idx], tp[:, 1])
        wf_aucs[str(yr)] = {"auc_doa": round(float(auc_d), 4), "auc_sl": round(float(auc_s), 4)}
        vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
        print(f"  Year {yr}: N={len(te_idx):4d} | OOS AUC_DOA={auc_d:.4f} | OOS AUC_SL={auc_s:.4f} | Peak VRAM={vram_mb:.0f}MB | {time.time()-t_f:.1f}s", flush=True)

    vis_util = oos_vis[:, 2] + 1.10 * oos_vis[:, 3] - 0.85 * oos_vis[:, 0] - 0.45 * oos_vis[:, 1]
    vis_psup = oos_vis[:, 3]

    # Save OOS Vision predictions
    pd.DataFrame({
        "base": df["symbol"].str.split("/").str[0],
        "entry_ts": df["entry_ts"].to_numpy(dtype=np.int64),
        "vis_p_doa": oos_vis[:, 0],
        "vis_p_sl": oos_vis[:, 1],
        "vis_exp_r": oos_vis[:, 2],
        "vis_p_sup": oos_vis[:, 3],
        "vis_util": vis_util,
    }).to_parquet(OOS_VISION_PQ, index=False)

    # [2/3] Compare BASE vs PA-A (20%) vs Chart-Vision Only (20%) vs MULTIMODAL (PA-A AND Vision / Rank-Fusion)
    wf_pa = pd.read_parquet(SL_AI_DIR / "lm_v4_wf_mults.parquet")
    tmp = df[["symbol", "entry_ts"]].copy()
    tmp["base"] = tmp["symbol"].str.split("/").str[0]
    mg = tmp.merge(wf_pa[["base", "entry_ts", "base_mult"]], on=["base", "entry_ts"], how="left")
    keep_pa20 = mg["base_mult"].fillna(1.0).to_numpy() > 0.5

    def get_vis_keep(q: float) -> np.ndarray:
        km = np.ones(n, dtype=bool)
        for yr, vu in val_vis_util.items():
            thr_u = float(np.quantile(vu, q))
            thr_s = float(np.quantile(val_vis_psup[yr], 0.85))
            m_yr = (df["year"].to_numpy() == yr)
            km[m_yr] = ~((vis_util[m_yr] <= thr_u) & (vis_psup[m_yr] < thr_s))
        return km

    keep_vis15 = get_vis_keep(0.15)
    keep_vis20 = get_vis_keep(0.20)
    keep_vis30 = get_vis_keep(0.30)
    # Multimodal Consensus: block if PA-A blocks OR Vision detects extreme ugly chart (bottom 15%)
    keep_mm_or = keep_pa20 & keep_vis15
    # Multimodal Strict Agreement: block ONLY if BOTH PA-A and Vision agree it's bad (bottom 30%)
    keep_mm_and = ~((~keep_pa20) & (~keep_vis30))

    slices = [
        ("16 COIN BOT · OOS 2020-2026 (7 NAM)", df["symbol"].isin(BOT_16).to_numpy() & (df["year"].to_numpy() >= 2020)),
        ("16 COIN BOT · OOS 2023-2026 (FULL 5m+DERIV)", df["symbol"].isin(BOT_16).to_numpy() & (df["year"].to_numpy() >= 2023)),
        ("40 COIN TOP · OOS 2020-2026 (7 NAM)", df["symbol"].isin(top40).to_numpy() & (df["year"].to_numpy() >= 2020)),
        ("40 COIN TOP · OOS 2023-2026 (FULL DERIV)", df["symbol"].isin(top40).to_numpy() & (df["year"].to_numpy() >= 2023)),
    ]

    rep = {"device": str(device), "wf_aucs": wf_aucs, "results": {}}
    for title, sm in slices:
        base_n = int(sm.sum())
        print(f"\n{'='*112}\n {title}\n{'='*112}")
        print(f"{'Mo hinh':<30} | {'Lenh':>6} | {'Bo%':>5} | {'WR%':>6} | {'SL%':>5} | {'Tong R':>9} | {'Exp/L':>7} | {'PF':>5} | {'MaxDD':>7} | {'Recov':>6} | {'Sharpe':>6}")
        print("-" * 112)
        rep["results"][title] = {}
        for lbl, mask in [
            ("0. BASE (Goc)", sm),
            ("1. PA-A Tabular (20%)", sm & keep_pa20),
            ("2. Chart-Vision 2D-CNN (20%)", sm & keep_vis20),
            ("3. Chart-Vision 2D-CNN (30%)", sm & keep_vis30),
            ("4. MULTIMODAL (PA-A + Vis15)", sm & keep_mm_or),
            ("5. MULTIMODAL (Dong thuan)", sm & keep_mm_and),
        ]:
            m = calc_metrics(df.loc[mask, "net_r"].to_numpy(), df.loc[mask, "exit_type"].to_numpy(), df.loc[mask, "entry_ts"].to_numpy())
            drop = (1.0 - m["n"] / max(base_n, 1)) * 100.0
            print(f"{lbl:<30} | {m['n']:>6d} | {drop:>4.1f}% | {m['wr']:>5.2f}% | {m['sl']:>4.1f}% | {m['net_r']:>+8.1f}R | {m['exp']:>+6.3f}R | {m['pf']:>5.3f} | {m['dd']:>6.1f}R | {m['rec']:>6.2f} | {m['sh']:>6.2f}")
            rep["results"][title][lbl] = m

    # [3/3] Train Final Production Chart-Vision Model (2018-2025 + Val 2026) and save
    tr_p = np.where(df["year"].to_numpy() <= 2025)[0]
    va_p = np.where(df["year"].to_numpy() == 2026)[0]
    yr_arr = df["year"].to_numpy(dtype=np.float32)
    w_p = w_liq * np.exp(-np.log(2.0) * np.maximum(2025.0 - yr_arr, 0.0) / 3.0).astype(np.float32)
    prod_model, prod_auc = train_one_fold(imgs, tr_p, va_p, y_doa, y_sl, y_r, y_sup, w_p, device, epochs=18, batch_size=128)
    vp_p = predict_fold(prod_model, imgs, va_p, device)
    vp_u = vp_p[:, 2] + 1.10 * vp_p[:, 3] - 0.85 * vp_p[:, 0] - 0.45 * vp_p[:, 1]

    torch.save({
        "version": "ChartVision2D_3TF_v1",
        "state_dict": prod_model.state_dict(),
        "val26_auc": round(float(prod_auc), 4),
        "thr_q15": float(np.quantile(vp_u, 0.15)),
        "thr_q20": float(np.quantile(vp_u, 0.20)),
        "sup_thr_q85": float(np.quantile(vp_p[:, 3], 0.85)),
    }, MODEL_OUT)

    rep["prod_val26_auc"] = round(float(prod_auc), 4)
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    REPORT_OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSAVED {MODEL_OUT} (Val26 composite AUC={prod_auc:.4f}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
