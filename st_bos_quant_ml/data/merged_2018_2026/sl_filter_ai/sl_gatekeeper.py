"""
SL Gatekeeper v3 (LM v3) — Kiến trúc Hybrid 2 Tầng + Ký ức SL 8 Năm cho Bot K6-E5.

Hỗ trợ 3 chế độ:
  1. backend="local_ml_v3" (Mặc định, <3ms trên CPU):
     - Tự động truy hồi Top-35 lệnh lịch sử giống nhất trong 8 năm từ sl_memory_bank_v3.npz
     - Chạy Ensemble 3 họ (LightGBM + XGBoost + CatBoost) + 4 chuyên gia Failure Mode
     - Áp dụng Super-Win Guardrail + Continuous Sizing (0.0x / 0.5x / 1.0x / 1.25x)
  2. backend="hybrid_v3":
     - Tầng 1 lọc nhanh <3ms (chặn cứng lệnh quá xấu, cho qua lệnh quá đẹp)
     - Chỉ các lệnh nằm ở VÙNG XÁM mới đẩy sang Tầng 2 (LLM Referee kèm Top-5 ca SL lịch sử 8 năm)
  3. backend="llm_v3":
     - Gọi trực tiếp LLM đã fine-tune từ llm_sl_v3_train.jsonl (Ollama hoặc OpenAI-compatible API)
"""
from __future__ import annotations

import json
import os
import pickle
from typing import Any

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V3_MODEL_PATH = os.path.join(HERE, "sl_nham_gatekeeper_v3.pkl")
V1_MODEL_PATH = os.path.join(HERE, "sl_nham_gatekeeper.pkl")
MEMORY_BANK_PATH = os.path.join(HERE, "sl_memory_bank_v3.npz")

SYS_PROMPT_V3 = (
    "Bạn là AI Gatekeeper LM v3 chuyên suy luận từ ký ức SL 8 năm, ngữ cảnh BTC/Market Breadth và Derivatives "
    "cho chiến lược K6-E5 Crypto Futures. Trả về đúng 1 JSON hợp lệ gồm: "
    '{"reasoning_chain": [str], "failure_modes": [str], "verdict": "SKIP_SL_NHAM"|"WARN_HALF"|"PASS"|"BOOST_125", '
    '"size_mult": float, "sl_nham_prob": float, "super_win_prob": float}.'
)


class EpisodicSLMemory:
    """Truy hồi nhanh (<2ms) Top-K lệnh lịch sử giống nhất trong 8 năm (Causal)."""

    def __init__(self, bank_path: str, knn_meta: dict[str, Any]) -> None:
        self.cols: list[str] = list(knn_meta["cols"])
        self.med = np.asarray(knn_meta["med"], dtype=np.float64)
        self.iqr = np.asarray(knn_meta["iqr"], dtype=np.float64)
        self.k = int(knn_meta.get("k", 35))

        data = np.load(bank_path, allow_pickle=False)
        self.vectors = data["vectors"].astype(np.float32)
        self.entry_ts = data["entry_ts"]
        self.exit_ts = data["exit_ts"]
        self.symbols = data["symbols"]
        self.sides = data["sides"]
        self.is_sl_nham = data["is_sl_nham"].astype(np.float32)
        self.is_full_sl = data["is_full_sl"].astype(np.float32)
        self.is_super_win = data["is_super_win"].astype(np.float32)
        self.net_r = np.clip(data["net_r"].astype(np.float32), -1.5, 6.0)
        self.max_r = np.clip(data["max_r"].astype(np.float32), 0.0, 10.0)

    def _encode(self, features: dict[str, Any]) -> np.ndarray:
        raw = np.array([
            float(features[c]) if (c in features and features[c] is not None and not np.isnan(float(features[c]))) else self.med[i]
            for i, c in enumerate(self.cols)
        ], dtype=np.float64)
        z = np.clip((raw - self.med) / self.iqr, -4.0, 4.0)
        nrm = float(np.linalg.norm(z))
        return (z / max(nrm, 1e-9)).astype(np.float32)

    def query(self, features: dict[str, Any], top_cases: int = 5, before_ts: int | None = None) -> tuple[dict[str, float], list[dict[str, Any]]]:
        q = self._encode(features)
        if before_ts is not None:
            mask = self.exit_ts < int(before_ts)
            idxs = np.where(mask)[0]
            if len(idxs) < self.k:
                return {}, []
            sims = self.vectors[idxs] @ q
            local_top = np.argpartition(sims, -self.k)[-self.k:]
            top_idx = idxs[local_top]
            top_sims = sims[local_top]
        else:
            sims = self.vectors @ q
            top_idx = np.argpartition(sims, -self.k)[-self.k:]
            top_sims = sims[top_idx]

        w = np.maximum(top_sims, 0.05) ** 2
        w /= max(float(w.sum()), 1e-9)

        mem_feats = {
            "mem_sl_nham_rate_k35": float(np.dot(w, self.is_sl_nham[top_idx])),
            "mem_full_sl_rate_k35": float(np.dot(w, self.is_full_sl[top_idx])),
            "mem_mean_r_k35": float(np.dot(w, self.net_r[top_idx])),
            "mem_super_win_rate_k35": float(np.dot(w, self.is_super_win[top_idx])),
            "mem_med_maxr_k35": float(np.median(self.max_r[top_idx])),
            "mem_avg_sim_k35": float(np.mean(top_sims)),
        }

        order = np.argsort(top_sims)[::-1][:top_cases]
        cases = []
        for o in order:
            gi = int(top_idx[o])
            dt_s = pd.to_datetime(int(self.entry_ts[gi]), unit="ms", utc=True).strftime("%Y-%m-%d")
            outcome = (
                "SL_NHAM" if self.is_sl_nham[gi] > 0.5 else (
                    "SUPER_WIN" if self.is_super_win[gi] > 0.5 else (
                        "WIN/TRAIL" if self.net_r[gi] > 0.2 else ("BE" if self.net_r[gi] >= -0.1 else "SL")
                    )
                )
            )
            cases.append({
                "date": dt_s,
                "symbol": str(self.symbols[gi]),
                "side": str(self.sides[gi]).upper(),
                "sim": round(float(top_sims[o]), 3),
                "outcome": outcome,
                "net_r": round(float(self.net_r[gi]), 2),
                "max_r": round(float(self.max_r[gi]), 2),
            })
        return mem_feats, cases


class SLGatekeeper:
    def __init__(
        self,
        backend: str = "local_ml_v3",
        model_path: str | None = None,
        memory_bank_path: str = MEMORY_BANK_PATH,
        enable_boost_125: bool = True,
        llm_model: str = "k6e5-sl-filter-v3:latest",
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
    ) -> None:
        # Backward compatibility: backend="local_ml" auto-upgrades to v3 if available
        if backend == "local_ml":
            backend = "local_ml_v3" if os.path.exists(V3_MODEL_PATH) else "local_ml_v1"
        self.backend = backend
        self.enable_boost_125 = bool(enable_boost_125)
        self.llm_model = llm_model
        self.llm_base_url = llm_base_url or os.getenv("LLM_BASE_URL")
        self.llm_api_key = llm_api_key or os.getenv("LLM_API_KEY", "ollama")

        chosen_path = model_path or (V3_MODEL_PATH if os.path.exists(V3_MODEL_PATH) else V1_MODEL_PATH)
        with open(chosen_path, "rb") as f:
            self._bundle: dict[str, Any] = pickle.load(f)

        self.is_v3 = self._bundle.get("version") == "LM_v3"
        self.memory: EpisodicSLMemory | None = None
        if self.is_v3 and os.path.exists(memory_bank_path) and "knn_meta" in self._bundle:
            self.memory = EpisodicSLMemory(memory_bank_path, self._bundle["knn_meta"])

    def _score_v3(self, feat: dict[str, Any]) -> dict[str, Any]:
        b = self._bundle
        cols = b["feature_cols"]
        row = {c: (float(feat[c]) if c in feat and feat[c] is not None else np.nan) for c in cols}
        X = pd.DataFrame([row], columns=cols).replace([np.inf, -np.inf], np.nan)

        if b.get("cat_cls") is not None:
            p_sl = float(
                0.35 * b["lgb_cls"].predict_proba(X)[0, 1]
                + 0.30 * b["xgb_cls"].predict_proba(X)[0, 1]
                + 0.35 * b["cat_cls"].predict_proba(X)[0, 1]
            )
        else:
            p_sl = float(0.5 * b["lgb_cls"].predict_proba(X)[0, 1] + 0.5 * b["xgb_cls"].predict_proba(X)[0, 1])

        if b.get("cat_reg") is not None:
            exp_r = float(
                0.35 * b["lgb_reg"].predict(X)[0]
                + 0.30 * b["xgb_reg"].predict(X)[0]
                + 0.35 * b["cat_reg"].predict(X)[0]
            )
        else:
            exp_r = float(0.5 * b["lgb_reg"].predict(X)[0] + 0.5 * b["xgb_reg"].predict(X)[0])

        if b.get("cat_sup") is not None:
            p_sup = float(0.5 * b["lgb_sup"].predict_proba(X)[0, 1] + 0.5 * b["cat_sup"].predict_proba(X)[0, 1])
        else:
            p_sup = float(b["lgb_sup"].predict_proba(X)[0, 1])

        utility = exp_r - 0.85 * p_sl + 1.25 * p_sup
        fm_scores = {k: round(float(m.predict_proba(X)[0, 1]), 3) for k, m in b.get("fm_models", {}).items()}
        return {
            "p_sl": p_sl,
            "exp_r": exp_r,
            "p_sup": p_sup,
            "utility": utility,
            "fm_scores": fm_scores,
        }

    def _build_llm_prompt_v3(self, feat: dict[str, Any], cases: list[dict[str, Any]], scores: dict[str, Any]) -> str:
        side_str = "LONG" if int(feat.get("is_long", 1)) == 1 else "SHORT"
        ok4, ok1 = int(feat.get("ok_4h", 1)), int(feat.get("ok_1h", 1))
        htf_str = "Thuận 4H+1H" if (ok4 and ok1) else ("Thuận 4H" if ok4 else "Ngược 4H (1H sớm)")
        cases_lines = [
            f"  #{i} [{c['date']} {c['symbol']} {c['side']} | sim={c['sim']:.2f}] -> {c['outcome']} (Net {c['net_r']:+.2f}R, MaxR {c['max_r']:.2f}R)"
            for i, c in enumerate(cases, 1)
        ] or ["  (Không có dữ liệu ký ức)"]
        return (
            f"Tín hiệu K6-E5 {feat.get('symbol', 'COIN/USDT')} {side_str} | HTF: {htf_str} | SL: {feat.get('sl_pct', 1.5):.2f}%\n"
            f"- Cấu trúc & Whipsaw: ST_flip_12h={int(feat.get('st_flips_12h', 0))}, ST_flip_24h={int(feat.get('st_flips_24h', 0))}, "
            f"Chop1H={feat.get('chop_1h', 50):.1f}, ADX1H={feat.get('adx_1h', 20):.1f}, ER12h={feat.get('er_12h', 0.2):.2f}, "
            f"Room1H={feat.get('room_1h_r', 1.0):.2f}R, Pos24h={feat.get('pos_24h', 0.5)*100:.0f}%, EMADist={feat.get('ema_dist_atr', 2.0):.1f}ATR\n"
            f"- BTC & Market Breadth: BTC_1H={int(feat.get('btc_aligned_1h', 1)):+d}, BTC_4H={int(feat.get('btc_aligned_4h', 1)):+d}, "
            f"BTC_Ret4h={feat.get('btc_ret_4h_dir', 0)*100:+.2f}%, MktSTAligned={feat.get('mkt_pct_st_aligned', 0.5)*100:.0f}%\n"
            f"- Derivatives: FundingZ={feat.get('funding_z30d_dir', 0):+.2f}, OI4h={feat.get('oi_chg_4h', 0)*100:+.1f}%, "
            f"SmartMoneyDiv={feat.get('smart_money_div_dir', 0):+.2f}, Taker={feat.get('taker_ratio_dir', 0):+.2f}\n"
            f"- Quant Core Tầng 1: Utility={scores['utility']:+.3f}, E[R]={scores['exp_r']:+.3f}, P_SL={scores['p_sl']:.1%}, P_Super={scores['p_sup']:.1%}, FailureModes={scores['fm_scores']}\n"
            f"- Ký ức 8 năm (Top-35): MemSLRate={feat.get('mem_sl_nham_rate_k35', 0.38)*100:.0f}%, MemMeanR={feat.get('mem_mean_r_k35', 0):+.2f}R, MemSuper={feat.get('mem_super_win_rate_k35', 0.08)*100:.0f}%\n"
            f"- Top-5 lệnh lịch sử giống nhất trong 8 năm:\n" + "\n".join(cases_lines)
        )

    def _call_llm(self, prompt: str) -> dict[str, Any]:
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": self.llm_api_key}
        if self.llm_base_url:
            kwargs["base_url"] = self.llm_base_url
        client = OpenAI(**kwargs)
        resp = client.chat.completions.create(
            model=self.llm_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYS_PROMPT_V3},
                {"role": "user", "content": prompt},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        return json.loads(raw)

    def evaluate(self, features: dict[str, Any], before_ts: int | None = None) -> dict[str, Any]:
        feat = dict(features)
        top_cases: list[dict[str, Any]] = []

        # Auto-retrieve 8-Year Episodic SL Memory if not pre-filled
        if self.memory is not None and "mem_sl_nham_rate_k35" not in feat:
            mem_feats, top_cases = self.memory.query(feat, top_cases=5, before_ts=before_ts)
            feat.update(mem_feats)
        elif self.memory is not None and self.backend in ("hybrid_v3", "llm_v3"):
            _, top_cases = self.memory.query(feat, top_cases=5, before_ts=before_ts)

        scores = self._score_v3(feat)
        u = scores["utility"]
        p_sl = scores["p_sl"]
        exp_r = scores["exp_r"]
        p_sup = scores["p_sup"]

        thr_blk = float(self._bundle["thr_block_util"])
        thr_wrn = float(self._bundle["thr_warn_util"])
        thr_bst = float(self._bundle["thr_boost_util"])
        sup_thr = float(self._bundle["sup_guard_thr"])

        # Top failure reasons from multi-task heads
        fm_map = {
            "fm_whipsaw": "Răng cưa/Sideway",
            "fm_wall_exhaust": "Đuối sức sát tường",
            "fm_btc_headwind": "Ngược pha BTC/Thị trường",
            "fm_crowd_squeeze": "Crowded Funding/OI Squeeze",
        }
        active_fms = [fm_map[k] for k, v in scores["fm_scores"].items() if v >= 0.25 and k in fm_map]

        in_gray_zone = (thr_blk < u <= thr_wrn) or (u <= thr_blk and p_sup >= sup_thr)

        if self.backend == "llm_v3" or (self.backend == "hybrid_v3" and in_gray_zone and self.llm_base_url):
            try:
                parsed = self._call_llm(self._build_llm_prompt_v3(feat, top_cases, scores))
                v = str(parsed.get("verdict", "PASS")).upper()
                sm = float(parsed.get("size_mult", 0.0 if v == "SKIP_SL_NHAM" else (0.5 if v == "WARN_HALF" else (1.25 if v == "BOOST_125" else 1.0))))
                if not self.enable_boost_125 and sm > 1.0:
                    sm = 1.0
                return {
                    "verdict": v,
                    "size_mult": sm,
                    "utility": round(u, 4),
                    "exp_r": round(exp_r, 4),
                    "sl_nham_prob": round(p_sl, 3),
                    "super_win_prob": round(p_sup, 3),
                    "failure_modes": parsed.get("failure_modes", active_fms),
                    "reasoning_chain": parsed.get("reasoning_chain", []),
                    "similar_cases_8y": top_cases[:3],
                    "tier": "TIER2_LLM_REFEREE",
                    "reason": " | ".join(parsed.get("reasoning_chain", [])) or f"LLM v3 verdict={v}",
                }
            except Exception:
                pass  # Graceful fallback to Tier-1 Quant Core

        if u <= thr_blk and p_sup < sup_thr:
            verdict, sm = "SKIP_SL_NHAM", 0.0
            reason = f"Chặn SL nhảm LM v3 (Util={u:+.3f}, P_SL={p_sl:.1%}, MemSL={feat.get('mem_sl_nham_rate_k35', 0):.0%})"
            if active_fms:
                reason += f" | Rủi ro: {', '.join(active_fms)}"
        elif u <= thr_wrn:
            verdict, sm = "WARN_HALF", 0.5
            guard_note = " [Super-Win Guardrail cứu]" if (u <= thr_blk and p_sup >= sup_thr) else ""
            reason = f"Vùng xám{guard_note} (Util={u:+.3f}, P_SL={p_sl:.1%}, P_Super={p_sup:.1%}) -> hạ 0.5x"
        elif self.enable_boost_125 and u >= thr_bst:
            verdict, sm = "BOOST_125", 1.25
            reason = f"Setup tinh hoa LM v3 (Util={u:+.3f}, E[R]={exp_r:+.3f}, P_Super={p_sup:.1%}) -> tăng 1.25x"
        else:
            verdict, sm = "PASS", 1.0
            reason = f"Đạt chuẩn LM v3 (Util={u:+.3f}, E[R]={exp_r:+.3f}, P_SL={p_sl:.1%})"

        return {
            "verdict": verdict,
            "size_mult": sm,
            "utility": round(u, 4),
            "exp_r": round(exp_r, 4),
            "sl_nham_prob": round(p_sl, 3),
            "super_win_prob": round(p_sup, 3),
            "failure_modes": active_fms,
            "similar_cases_8y": top_cases[:3],
            "tier": "TIER1_QUANT_V3",
            "reason": reason,
        }


if __name__ == "__main__":
    gk = SLGatekeeper(backend="local_ml_v3")
    sample_bad = {
        "symbol": "ETH/USDT", "is_long": 1, "ok_4h": 0, "ok_1h": 1,
        "st_flips_12h": 4, "st_flips_24h": 7, "ema200_x_12h": 6,
        "chop_15m": 64.0, "chop_1h": 62.0, "adx_15m": 12.0, "adx_1h": 14.0,
        "er_12h": 0.08, "pos_24h": 0.94, "room_1h_r": 0.25, "ema_dist_atr": 5.5,
        "sl_pct": 2.1, "vol_ratio": 1.3, "body_ratio": 0.46, "opp_wick_ratio": 0.28,
        "rsi_aligned": 72.0, "m15_vol_ratio": 1.32,
        "btc_aligned_st": -1.0, "btc_aligned_1h": -1.0, "btc_ret_4h_dir": -0.025,
        "mkt_pct_st_aligned": 0.28, "coin_sl_streak": 2.0, "mkt_sl_rate_24h": 0.55,
    }
    print("Smoke test LM v3 (bad setup):", json.dumps(gk.evaluate(sample_bad), ensure_ascii=False, indent=2))
