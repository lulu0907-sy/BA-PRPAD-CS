#!/usr/bin/env python3
"""Complete remaining R4 server checks:
  1) Audit completed A03 evaluation & evidence archive (SHA-256 + summary tables).
  2) Independently recompute R4's 90-case non-border deduplicated HOLD (96 & 95 CAL)
     and 86-case zero-clipping (24 conditions) paired bootstrap sensitivities.
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

TRAPZ = getattr(np, "trapezoid", np.trapz)

A01_ZIP = Path("/data/sy/BA-PRAD/IJDE_A01_A04_SUPPLEMENT.zip")
A03_DIR = Path("/data/sy/BA-PRAD/IJDE_A03_EVAL_20261218_210742_54503")
A03_TAR = Path("/data/sy/BA-PRAD/IJDE_A03_EVIDENCE_20261218_210742_54503.tar.gz")
L1_ZIP  = Path("/data/sy/BA-PRAD/github_release_review_20261206_201859/BA-PRPAD-CS_LEVEL1_RESULTS.zip")
OUT     = Path("/data/sy/BA-PRAD/r4_pre_submission_audit/r4_audit_outputs")
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_zip_csv(zf: zipfile.ZipFile, suffix: str) -> pd.DataFrame:
    matches = [n for n in zf.namelist() if n.endswith(suffix)]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 match for {suffix}, got {matches}")
    comp = "gzip" if matches[0].endswith(".gz") else None
    return pd.read_csv(
        io.BytesIO(zf.read(matches[0])),
        compression=comp,
        float_precision="round_trip",
        low_memory=False,
    )


def parse_keys(df: pd.DataFrame) -> pd.DataFrame:
    parts = df["case_uid"].str.split("|", expand=True)
    out = df.copy()
    out["k_unit"] = parts[0] + "_" + parts[1]
    out["k_file"] = parts[2]
    out["k_pid"] = parts[3].astype(np.int64)
    return out


def integrate_pauc(x: np.ndarray, y: np.ndarray) -> float:
    x = np.r_[0.0, x]
    y = np.r_[0.0, y]
    xx, idx = np.unique(x, return_inverse=True)
    yy = np.zeros(len(xx))
    np.maximum.at(yy, idx, y)
    yy = np.maximum.accumulate(yy)
    assert xx[-1] >= 0.30, f"Max burden {xx[-1]} < 0.30"
    bx = np.r_[xx[xx < 0.30], 0.30]
    return float(TRAPZ(np.interp(bx, xx, yy), bx) / 0.30)


def batched_pauc(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    keep = np.c_[np.diff(x, axis=1) > 0, np.ones(len(x), dtype=bool)]
    rows = np.arange(len(x))[:, None]
    end = np.minimum.accumulate(
        np.where(keep, np.arange(x.shape[1]), x.shape[1])[:, ::-1], axis=1
    )[:, ::-1]
    right = y[rows, end]
    left_x = np.c_[np.zeros(len(x)), x[:, :-1]]
    left_y = np.c_[np.zeros(len(x)), right[:, :-1]]
    width = np.clip(x, 0.0, 0.30) - np.clip(left_x, 0.0, 0.30)
    slope = np.divide(right - left_y, x - left_x, out=np.zeros_like(x), where=x > left_x)
    return np.sum(width * (left_y + width * slope / 2.0), axis=1) / 0.30


def strat_weights(frame: pd.DataFrame, rng: np.random.Generator, reps: int) -> np.ndarray:
    units = frame.groupby("case_uid", sort=True)["unit"].first().to_numpy()
    w = np.zeros((reps, len(units)), dtype=float)
    for u in np.unique(units):
        ix = np.flatnonzero(units == u)
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)), size=reps)
    return w


def run_boot(ev_df: pd.DataFrame, bg_df: pd.DataFrame, grids: dict, reps: int = 10000, seed: int = 20261219) -> dict:
    ba, cs = "BA-PRPAD", "BA-PRPAD-CS"
    rng = np.random.default_rng(seed)
    we = strat_weights(ev_df, rng, reps)
    wb = strat_weights(bg_df, rng, reps)
    nb = wb @ bg_df.groupby("case_uid", sort=True).size().to_numpy(dtype=float)

    def ccounts(df, col, m):
        flags = df[col].to_numpy()[:, None] > grids[m]
        return pd.DataFrame(flags).groupby(df["case_uid"].to_numpy(), sort=True).sum().to_numpy(dtype=float)

    xs = {m: (wb @ ccounts(bg_df, m, m)) / nb[:, None] for m in (ba, cs)}
    xs_pt = {m: (bg_df[m].to_numpy()[:, None] > grids[m]).mean(axis=0) for m in (ba, cs)}
    n_slots = ev_df.query("fraction==1.0 and shape=='compact' and delta==0.15").shape[0]
    mid_pt, full_pt, mid_bt, full_bt = [], [], [], []

    for (f, shape, d), g in ev_df[ev_df["fraction"].isin([0.4, 0.6, 1.0])].groupby(["fraction", "shape", "delta"]):
        if f == 1.0 and shape == "dispersed":
            continue
        assert len(g) == n_slots, f"Slot mismatch {len(g)} vs {n_slots}"
        pt = (
            integrate_pauc(xs_pt[cs], (g[cs].to_numpy()[:, None] > grids[cs]).mean(axis=0))
            - integrate_pauc(xs_pt[ba], (g[ba].to_numpy()[:, None] > grids[ba]).mean(axis=0))
        )
        bt = (
            batched_pauc(xs[cs], (we @ ccounts(g, cs, cs)) / n_slots)
            - batched_pauc(xs[ba], (we @ ccounts(g, ba, ba)) / n_slots)
        )
        if f in (0.4, 0.6):
            mid_pt.append(pt)
            mid_bt.append(bt)
        else:
            full_pt.append(pt)
            full_bt.append(bt)

    m_est, f_est = float(np.mean(mid_pt)), float(np.mean(full_pt))
    i_est = f_est - m_est
    m_d, f_d = np.mean(mid_bt, axis=0), np.mean(full_bt, axis=0)
    i_d = f_d - m_d
    return {
        "cases": int(ev_df["case_uid"].nunique()),
        "event_slots_per_cond": int(n_slots),
        "bg_cases": int(bg_df["case_uid"].nunique()),
        "bg_slots": int(len(bg_df)),
        "mid_est": round(m_est, 4),
        "mid_ci": [round(float(v), 4) for v in np.quantile(m_d, [0.025, 0.975])],
        "full_est": round(f_est, 4),
        "full_ci": [round(float(v), 4) for v in np.quantile(f_d, [0.025, 0.975])],
        "inter_est": round(i_est, 4),
        "inter_ci": [round(float(v), 4) for v in np.quantile(i_d, [0.025, 0.975])],
    }


def main():
    summary = {}

    # ------------------------------------------------------------------
    # PART 1: Audit completed A03 evaluation & evidence tarball
    # ------------------------------------------------------------------
    print("================ [1] COMPLETED A03 AUDIT ================")
    a03_hash = sha256_file(A03_TAR) if A03_TAR.exists() else "MISSING"
    print(f"A03 evidence archive: {A03_TAR} (SHA-256: {a03_hash})")

    a03_sup = pd.read_csv(A03_DIR / "A03_support.csv")
    a03_vs  = pd.read_csv(A03_DIR / "A03_vs_A02.csv")
    a03_fit = pd.read_csv(A03_DIR / "A03_fit_count_comparison.csv")
    a03_bt  = pd.read_csv(A03_DIR / "A03_HOLD_bootstrap.csv")

    print("\n--- A03_support.csv ---")
    print(a03_sup.to_string(index=False))
    print("\n--- A03_vs_A02.csv ---")
    print(a03_vs.to_string(index=False))
    print("\n--- A03_fit_count_comparison.csv summary ---")
    print("Columns:", a03_fit.columns.tolist(), "| rows:", len(a03_fit))
    for col in a03_fit.columns:
        if any(k in col.lower() for k in ("fit", "ok", "status", "trained", "overlap", "cal")):
            vc = a03_fit[col].value_counts(dropna=False).head(5).to_dict()
            if len(vc) <= 5:
                print(f"  {col}: {vc}")
    print("\n--- A03_HOLD_bootstrap.csv (CS vs BA / IForestTime) ---")
    print(a03_bt.head(12).to_string(index=False))

    summary["a03"] = {
        "evidence_tar": str(A03_TAR),
        "evidence_sha256": a03_hash,
        "support": a03_sup.to_dict(orient="records"),
        "vs_a02": a03_vs.to_dict(orient="records"),
        "fit_rows": int(len(a03_fit)),
    }

    # ------------------------------------------------------------------
    # PART 2: 90-case non-border & 86-case zero-clipping sensitivity
    # ------------------------------------------------------------------
    print("\n================ [2] R4 90-CASE & 86-CASE SENSITIVITY ================")
    with zipfile.ZipFile(A01_ZIP) as za:
        edge = read_zip_csv(za, "selected_parcel_edge_flags.csv.gz")
    edge_keys = set(
        zip(
            edge.loc[edge["touches_outer_edge"], "unit"],
            edge.loc[edge["touches_outer_edge"], "file"],
            edge.loc[edge["touches_outer_edge"], "parcel_id"].astype(np.int64),
        )
    )

    with zipfile.ZipFile(L1_ZIP) as zl:
        bg = read_zip_csv(zl, "E02_background_scores.csv.gz")
        th = read_zip_csv(zl, "F02_threshold_grid.csv")
        cal_all = read_zip_csv(zl, "six_method_clean_scores.csv.gz").merge(
            read_zip_csv(zl, "E06_background_membership.csv"),
            on=["case_uid", "raw_index"],
            validate="one_to_one",
        )
        cal = cal_all[cal_all["split"] == "CAL"].copy()
        joint_ids = set(read_zip_csv(zl, "new_joint_clip_block_index.csv")["case_uid"])
        ev = read_zip_csv(zl, "E03_E04_slot_audit.csv.gz")
        ev = ev[ev["case_uid"].isin(joint_ids)].copy()
        s03_clip = read_zip_csv(zl, "S03/clipping.csv")

        unit_clip_names = sorted(n for n in zl.namelist() if n.endswith("/clips.csv.gz") and "/S03/" in n)
        unit_clips = pd.concat(
            [pd.read_csv(io.BytesIO(zl.read(n)), compression="gzip", low_memory=False) for n in unit_clip_names],
            ignore_index=True,
        ) if unit_clip_names else pd.DataFrame()

    ba, cs = "BA-PRPAD", "BA-PRPAD-CS"
    grids_96 = {m: th[th["method"] == m].sort_values("q")["threshold"].to_numpy() for m in (ba, cs)}
    cal_95 = cal[~cal["case_uid"].str.contains(r"2020\|.*\|1535629\|", regex=True)].copy()
    assert cal_95["case_uid"].nunique() == 95 and len(cal_95) == 3027
    q_grid = np.linspace(0.0, 1.0, 101)
    grids_95 = {m: np.quantile(cal_95[m].to_numpy(), 1.0 - q_grid, method="higher") for m in (ba, cs)}

    # (A) 90-case non-border deduplicated HOLD
    dup_pat = r"2019\|.*\|893600\||2020\|.*\|1535629\|"
    ev_k = parse_keys(ev)
    bg_k = parse_keys(bg)
    ev_is_bdr = np.array([k in edge_keys for k in zip(ev_k["k_unit"], ev_k["k_file"], ev_k["k_pid"])])
    bg_is_bdr = np.array([k in edge_keys for k in zip(bg_k["k_unit"], bg_k["k_file"], bg_k["k_pid"])])

    ev_90 = ev[(~ev_is_bdr) & (~ev["case_uid"].str.contains(dup_pat, regex=True))].copy()
    bg_nb = bg[(~bg_is_bdr) & (~bg["case_uid"].str.contains(dup_pat, regex=True))].copy()

    r90_96 = run_boot(ev_90, bg_nb, grids_96)
    r90_95 = run_boot(ev_90, bg_nb, grids_95)
    print("\n[90-case Non-border Dedup | 96 CAL]:", json.dumps(r90_96))
    print("[90-case Non-border Dedup | 95 CAL]:", json.dumps(r90_95))

    # (B) 86-case zero-clipping across all 24 conditions
    print("\n--- S03/clipping.csv columns & head ---")
    print(s03_clip.columns.tolist())
    print(s03_clip.head(3).to_string(index=False))

    def find_clipped_cases(df):
        sub = df[df["case_uid"].isin(joint_ids)].copy()
        bad_kw = ("pass", "ok", "valid", "flag", "limit", "thresh", "keep", "subset", "eligible")
        cols = [
            c for c in sub.columns
            if "clip" in c.lower()
            and not any(bk in c.lower() for bk in bad_kw)
            and pd.api.types.is_numeric_dtype(sub[c])
            and not pd.api.types.is_bool_dtype(sub[c])
        ]
        return cols, set(sub.loc[(sub[cols] > 0).any(axis=1), "case_uid"])

    clip_cols, clipped_ids = find_clipped_cases(s03_clip)
    n_zero = len(joint_ids - clipped_ids)
    print(f"From S03/clipping.csv (cols={clip_cols}): clipped={len(clipped_ids)}, zero-clip={n_zero}")

    if n_zero != 86 and len(unit_clips):
        print("Checking per-unit S03/*/clips.csv.gz:", unit_clips.columns.tolist())
        clip_cols, clipped_ids = find_clipped_cases(unit_clips)
        n_zero = len(joint_ids - clipped_ids)
        print(f"From S03/*/clips.csv.gz (cols={clip_cols}): clipped={len(clipped_ids)}, zero-clip={n_zero}")

    ev_86 = ev[~ev["case_uid"].isin(clipped_ids)].copy()
    r86_96 = run_boot(ev_86, bg, grids_96)
    print("[86-case Zero-clipping    | 96 CAL]:", json.dumps(r86_96))

    summary["sensitivity"] = {
        "nonborder_90_cal96": r90_96,
        "nonborder_90_cal95": r90_95,
        "zero_clip_86_cal96": r86_96,
        "clip_cols_used": clip_cols,
    }

    out_path = OUT / "r4_a03_and_90_86_verified.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete verification JSON to: {out_path}")


if __name__ == "__main__":
    main()
