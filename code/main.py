#!/usr/bin/env python3
"""
SLEEP-XR 2027 workshop paper: reproducible figures, evidence-map table and protocol schema.

Paper (anonymised for review):
    "Sick, Sleepy, or Spent? Separating Cybersickness from Sopite and Fatigue in
     Shift-Length XR"

What this script builds (all paths relative to the repository root):
    figures/fig1_s3_model.pdf|png       S3 model diagram (Fig. 1)
    figures/fig2_protocol.pdf|png       Three-process-model drift + sampling schedule (Fig. 2)
    data/tpm_drift_8h.csv               Model alertness drift for 8-h sessions by start time
    figures/table_evidence_map.tex      Body rows of Table 2, generated from data/evidence_map.csv
    protocol/s3_core_set.json           Core-protocol measures, cadence and data dictionary for pooling

Usage:
    python code/main.py                 # build everything
    python code/main.py --selftest      # also run the analysis template on SYNTHETIC data
                                        # (pipeline check only; nothing from it appears in the paper)

Requirements: Python >= 3.9, numpy, pandas, matplotlib; scipy for the sample-size note;\nstatsmodels only for --selftest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
PROTO_DIR = ROOT / "protocol"
DATA_CSV = ROOT / "data" / "evidence_map.csv"

# ---------------------------------------------------------------------------------------
# Visual identity. Categorical slots 1-3 of a validated colour-blind-safe palette
# (all-pairs CVD dE >= 9.2, normal-vision dE >= 24). Identity is never colour-alone:
# every series is also direct-labelled and has its own line style.
# ---------------------------------------------------------------------------------------
SICK, SLEEPY, SPENT = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, NEUTRAL_FILL = "#e1e0d9", "#c3c2b7", "#f0efec"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 6.2,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,  # embed TrueType (IEEE PDF eXpress friendly)
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    }
)


# VGTC layout: one column is 3.334 in and the full text block 7.00 in wide. Figures are
# drawn at exactly these sizes and saved untrimmed, so \includegraphics places them at
# scale 1.0 and every label keeps its nominal point size.
COL_W, TXT_W = 3.334, 7.00


def _save(fig, stem: str, tight: bool = False) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", facecolor="white", **kw)
    plt.close(fig)


def _box(ax, x0, y0, w, h, edge, fill="white", lw=0.9, bar=None):
    """Rounded box; optional coloured identity bar on the left edge."""
    ax.add_patch(
        FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                       linewidth=lw, edgecolor=edge, facecolor=fill, zorder=2)
    )
    if bar:
        ax.add_patch(Rectangle((x0, y0), 0.012, h, facecolor=bar, edgecolor="none", zorder=3))


def _arrow(ax, p0, p1, color=INK2, ls="-", lw=0.8, rad=0.0, head=5):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head*0.06},head_width={head*0.035}",
                        connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, linestyle=ls,
                        shrinkA=0, shrinkB=0, zorder=4, mutation_scale=10)
    )


# ---------------------------------------------------------------------------------------
# Figure 1: the S3 (Sick-Sleepy-Spent) model
# ---------------------------------------------------------------------------------------
def figure1_s3_model() -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.86))
    ax.set_position([0, 0, 1, 1])          # fill the canvas, no outer margins
    ax.set_xlim(0.012, 1.004)
    ax.set_ylim(0.055, 1.006)
    ax.axis("off")

    # Moderators bar (acts on all three streams). The box is tall enough for both
    # lines of text to sit inside the frame at column width.
    MOD_Y0, MOD_H = 0.848, 0.152
    _box(ax, 0.10, MOD_Y0, 0.89, MOD_H, edge=BASELINE, fill=NEUTRAL_FILL)
    ax.text(0.545, MOD_Y0 + MOD_H - 0.036, "Moderators", ha="center", va="center",
            fontsize=8.0, weight="bold", color=INK)
    ax.text(0.545, MOD_Y0 + 0.054,
            "prior sleep & time awake · circadian phase (shift) · susceptibility\n"
            "adaptation history · content & device (locomotion, VAC, HMD mass)",
            ha="center", va="center", fontsize=6.3, color=INK2, linespacing=1.5)

    streams = [
        ("SICK", SICK, 0.615, ["nausea, disorientation", "(sensory conflict)"], "may re-rise; adapts over days"),
        ("SLEEPY", SLEEPY, 0.345, ["sopite drowsiness + sleep", "pressure + circadian phase"],
         "builds; worst at night; persists"),
        ("SPENT", SPENT, 0.075, ["visual (VAC), neck/HMD load,", "time-on-task fatigue"],
         "grows with hours worn"),
    ]
    x0, w, h = 0.10, 0.47, 0.215
    for name, col, y, desc, dyn in streams:
        _box(ax, x0, y, w, h, edge=col, fill="white", lw=1.0, bar=col)
        ax.text(x0 + 0.035, y + h - 0.040, name, ha="left", va="center", fontsize=8.6, weight="bold", color=INK)
        ax.text(x0 + 0.035, y + h - 0.092, desc[0], ha="left", va="center", fontsize=6.8, color=INK2)
        ax.text(x0 + 0.035, y + h - 0.135, desc[1], ha="left", va="center", fontsize=6.8, color=INK2)
        ax.text(x0 + 0.035, y + h - 0.182, dyn, ha="left", va="center", fontsize=6.6, color=INK, style="italic")

    _arrow(ax, (0.335, MOD_Y0), (0.335, 0.832), color=MUTED, lw=0.7)

    # Cross-stream links in the gaps (labels to the left of the arrows)
    _arrow(ax, (0.50, 0.613), (0.50, 0.562), color=SLEEPY, ls=(0, (2, 1.3)), lw=0.9)
    ax.text(0.485, 0.588, "sopite", ha="right", va="center", fontsize=6.3, color=INK2, style="italic")
    _arrow(ax, (0.50, 0.292), (0.50, 0.343), color=MUTED, ls=(0, (2, 1.3)), lw=0.8)
    ax.text(0.485, 0.318, "compounds", ha="right", va="center", fontsize=6.3, color=INK2, style="italic")

    # The SSQ composite pools items from all three streams
    ax.plot([0.082, 0.064, 0.064, 0.082], [0.80, 0.80, 0.09, 0.09], color=INK2, lw=0.7)
    ax.text(0.036, 0.445, "SSQ total pools items from all three", rotation=90, ha="center",
            va="center", fontsize=6.1, color=INK2)

    # Bus: every stream feeds every outcome
    bus_x = 0.635
    for _, _, y, _, _ in streams:
        ax.plot([x0 + w, bus_x], [y + h / 2, y + h / 2], color=INK2, lw=0.7, zorder=1)
    ax.plot([bus_x, bus_x], [0.075 + h / 2, 0.615 + h / 2], color=INK2, lw=0.7, zorder=1)

    outcomes = [
        (0.615, "Vigilance & task", ["PVT lapses,", "errors"]),
        (0.345, "Wellbeing", ["discomfort,", "dropout"]),
        (0.075, "Safety", ["aftereffects,", "drowsy commute"]),
    ]
    ox, ow = 0.695, 0.295
    for y, t1, t2 in outcomes:
        _box(ax, ox, y, ow, h, edge=BASELINE, fill="white", lw=0.9)
        ax.text(ox + ow / 2, y + h * 0.70, t1, ha="center", va="center", fontsize=7.4, weight="bold", color=INK)
        ax.text(ox + ow / 2, y + h * 0.43, t2[0], ha="center", va="center", fontsize=6.8, color=INK2)
        ax.text(ox + ow / 2, y + h * 0.23, t2[1], ha="center", va="center", fontsize=6.8, color=INK2)
        _arrow(ax, (bus_x, y + h / 2), (ox - 0.004, y + h / 2), color=INK2, lw=0.7)

    _save(fig, "fig1_s3_model")


# ---------------------------------------------------------------------------------------
# Figure 2: (a) three-process-model drift without XR, (b) sampling schedule of the core set
# ---------------------------------------------------------------------------------------
SHIFT_START_H = 22.0  # 22:00
SHIFT_LEN_H = 8.0
POST_LEN_H = 1.5


def _hhmm(h: float) -> str:
    h = h % 24
    return f"{int(h):02d}:{int(round((h % 1) * 60)):02d}"


def _clock_labels(ticks):
    out = []
    for t in ticks:
        hh = (SHIFT_START_H + t) % 24
        out.append(f"{int(hh):02d}:{int(round((hh % 1) * 60)):02d}")
    return out


# Three-process model of alertness (S + C), default parameters from
# Akerstedt, Folkard & Portin (2004), Aviat Space Environ Med 75(3 Suppl):A75-83.
# Alertness is on a 1-21 scale; 7 marks the model's sleepiness threshold.
TPM = dict(Sa=14.0, L=2.4, k=0.0353, M=2.5, acrophase=16.8, threshold=7.0)
WAKE_H = 7.0          # habitual wake-up time assumed for the worked example (no naps)
SESSION_H = 8.0


def tpm_alertness(clock_h, wake_h: float = WAKE_H):
    """Predicted alertness S+C at clock time `clock_h` (hours from midnight of day 0, may exceed 24),
    for continuous wakefulness since `wake_h`. Sleep inertia (W) is excluded, as in the published model."""
    clock_h = np.asarray(clock_h, dtype=float)
    t_awake = clock_h - wake_h
    S = TPM["L"] + (TPM["Sa"] - TPM["L"]) * np.exp(-TPM["k"] * t_awake)
    C = TPM["M"] * np.cos(np.pi / 12.0 * (clock_h - TPM["acrophase"]))
    return S + C


def tpm_drift_table(starts=None, length_h: float = SESSION_H) -> pd.DataFrame:
    """Change in predicted alertness over a session that contains NO XR effect at all."""
    if starts is None:
        starts = np.arange(8.0, 23.01, 0.5)
    a0, a1 = tpm_alertness(starts), tpm_alertness(starts + length_h)
    return pd.DataFrame({"start_h": starts, "alert_start": a0, "alert_end": a1, "drift": a1 - a0})


def core_set() -> dict:
    """Single source of truth for the protocol: used for Fig. 2b and protocol/s3_core_set.json."""
    micro = [round(x, 2) for x in np.arange(0.0, SHIFT_LEN_H + 1e-9, 0.5)]
    post = [SHIFT_LEN_H + d for d in (0.0, 0.5, 1.0, 1.5)]
    hourly = [float(h) for h in range(0, int(SHIFT_LEN_H) + 1)]
    return {
        "name": "S3 core protocol (Sick-Sleepy-Spent), v0.1 draft for discussion at SLEEP-XR 2027",
        "design_rules": [
            "Pair every XR session with a matched non-XR control session (same tasks, clock times and "
            "shift type), within subjects where feasible.",
            "Schedule by clock time, treat day vs. night shift as a factor, and record time awake and the "
            "last main sleep; never infer circadian phase from time on task.",
            "Give both arms the identical probe schedule: each probe is also a micro-break.",
            "Use the same external PVT device in both arms, score lapses as change from each participant's "
            "own baseline, and log every HMD-off interval.",
            "Pre-register stop rules and the end-of-session fitness-for-duty rule.",
        ],
        "measures": [
            {"id": "pre", "label": "Pre: sleep diary, time awake, MCTQ-Shift, MSSQ-short",
             "construct": "moderators", "times_h": [-0.5],
             "instruments": ["Consensus Sleep Diary items", "MCTQ-Shift", "MSSQ-short"]},
            {"id": "micro", "label": "Micro-probe (<=30 s): FMS, KSS, eye & neck 0-10",
             "construct": "SICK, SLEEPY, SPENT", "times_h": micro + post[1:],
             "instruments": ["FMS (0-20)", "KSS (1-9)", "eye strain NRS (0-10)", "neck/shoulder NRS (0-10)"]},
            {"id": "hourly", "label": "Hourly (~4 min): MSAQ sopite items + PVT-B",
             "construct": "SLEEPY (sopite), vigilance", "times_h": hourly + [SHIFT_LEN_H + 1.0],
             "instruments": ["MSAQ sopite-related subscale (4 items)", "PVT-B (3 min), external device"]},
            {"id": "ssq", "label": "SSQ (comparability with prior work)", "construct": "legacy composite",
             "times_h": [0.0, SHIFT_LEN_H], "instruments": ["SSQ (16 items)"]},
            {"id": "after", "label": "Aftereffects & fitness-for-duty check", "construct": "safety",
             "times_h": post, "instruments": ["postural check", "KSS + PVT-B decision rule"]},
            {"id": "log", "label": "Device log (HMD state, display luminance, frame rate, locomotion)", "construct": "exposure",
             "times_h": "continuous", "instruments": ["system log"]},
            {"id": "optional", "label": "Optional objective sopite markers", "construct": "SLEEPY (sopite)",
             "times_h": "continuous", "instruments": ["blink duration / eyelid closure (if eye tracking)",
                                                      "yawning counts"]},
        ],
        "data_dictionary": {
            "site_id": "string", "participant_id": "string (pseudonymous)", "session_id": "string",
            "condition": "XR | CONTROL", "device": "string (model, firmware)",
            "shift_type": "day | evening | night", "clock_time": "ISO 8601 with UTC offset",
            "min_since_session_start": "number", "hours_awake": "number",
            "last_main_sleep_h": "number", "probe_id": "micro | hourly | ssq | after | pre",
            "measure": "e.g. FMS, KSS, MSAQ_sopite, PVT_lapses, PVT_meanRT, SSQ_TS, EYE_NRS, NECK_NRS",
            "value": "number", "hmd_on": "boolean", "locomotion": "string", "fps_mean": "number",
            "display_luminance_nits": "number",
            "notes": "string",
        },
        "primary_estimand": "XR-attributable change per construct = difference-in-differences of "
                            "(XR - control) x time-on-task at matched clock times, per participant.",
    }


def figure2_protocol() -> None:
    fig = plt.figure(figsize=(TXT_W, 2.30))
    # explicit axes: (a) curves | label column | (b) schedule
    ax = fig.add_axes([0.058, 0.20, 0.372, 0.67])
    bx = fig.add_axes([0.700, 0.20, 0.280, 0.67])

    # ---- (a) three-process-model drift: what a shift does without any XR effect ----------
    clock = np.linspace(WAKE_H, WAKE_H + 24.0, 800)
    alert = tpm_alertness(clock)
    ax.axhline(TPM["threshold"], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(WAKE_H + 0.3, TPM["threshold"] - 0.55, "model sleepiness threshold (7)", fontsize=5.9,
            color=INK2, ha="left", va="top")
    sessions = [("Day session", 8.0, NEUTRAL_FILL), ("Night session", 22.0, GRID)]
    for name, st, col in sessions:
        ax.axvspan(st, st + SESSION_H, color=col, lw=0, zorder=0)
        a0, a1 = float(tpm_alertness(st)), float(tpm_alertness(st + SESSION_H))
        ax.plot([st, st + SESSION_H], [a0, a1], ls="none", marker="o", ms=3.2, color=INK, zorder=4)
        ax.text(st + SESSION_H / 2, 15.6, f"{name}\n{_hhmm(st)}\u2013{_hhmm(st + SESSION_H)}\n"
                f"\u0394 = {a1 - a0:+.1f}".replace("-", "\u2212"), ha="center", va="top", fontsize=6.0, color=INK)
    ax.plot(clock, alert, color=INK, lw=1.3, zorder=3)
    xt = [7, 11, 15, 19, 23, 27, 31]
    ax.set_xticks(xt)
    ax.set_xticklabels([_hhmm(x) for x in xt])
    ax.set_xlim(WAKE_H, WAKE_H + 24.0)
    ax.set_ylim(3.0, 16.0)
    ax.set_yticks([4, 7, 10, 13, 16])
    ax.set_ylabel("predicted alertness (TPM points, 1\u201321 scale)", fontsize=6.5)
    ax.set_xlabel("clock time after waking at 07:00 (no nap)", fontsize=6.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) Alertness change over an 8-h session with no XR effect", fontsize=7.2, loc="left",
                 color=INK, weight="bold")

    # ---- (b) sampling schedule -------------------------------------------------------------
    cs = core_set()
    short = {"pre": "Pre: sleep diary, MCTQ-Shift, MSSQ-short", "micro": "30-s probe: FMS, KSS, eye, neck",
             "hourly": "Hourly: MSAQ sopite items + PVT-B", "ssq": "SSQ (comparability)",
             "after": "Aftereffects & fitness-for-duty check", "log": "Device log: HMD state, luminance, fps"}
    rows = [r for r in cs["measures"] if r["id"] in short]   # optional markers are not drawn
    n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i
        bx.axhline(y, color=GRID, lw=0.5, zorder=0)
        if r["times_h"] == "continuous":
            bx.plot([0, SHIFT_LEN_H], [y, y], color=INK2, lw=2.0, solid_capstyle="butt", zorder=2)
        else:
            tt = np.array(r["times_h"], dtype=float)
            marker = {"pre": "s", "micro": "o", "hourly": "D", "ssq": "^", "after": "v"}[r["id"]]
            size = {"micro": 8, "hourly": 12}.get(r["id"], 14)
            bx.scatter(tt, np.full_like(tt, y), s=size, marker=marker, color=INK, edgecolor="white",
                       linewidth=0.35, zorder=3)
        bx.text(-0.95, y, short[r["id"]], ha="right", va="center", fontsize=6.0, color=INK)
    bx.axvspan(SHIFT_LEN_H, SHIFT_LEN_H + POST_LEN_H, facecolor="none", edgecolor=GRID,
               hatch="////", lw=0, zorder=0)
    bx.set_yticks([])
    bx.set_ylim(-0.6, n - 0.4)
    bticks = [0, 2, 4, 6, 8, 9.5]
    bx.set_xticks(bticks)
    bx.set_xticklabels(_clock_labels(bticks))
    bx.set_xlim(-0.75, SHIFT_LEN_H + POST_LEN_H + 0.55)
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.set_xlabel("identical clock times in XR and matched control", fontsize=6.5)
    fig.text(0.455, 0.925, "(b) Minimal S3 core protocol, showing what is sampled and when", fontsize=7.2, color=INK,
             weight="bold", ha="left", va="center")

    _save(fig, "fig2_protocol")


# ---------------------------------------------------------------------------------------
# Table 2 body generated from the coded evidence map
# ---------------------------------------------------------------------------------------
CODE2TEX = {"R": r"\cR", "E": r"\cE", "C": r"\cC", "Q": r"\cQ", "N": r"\cN", "U": r"\cU"}


def table_evidence_map() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV, dtype={'n': str})
    if "in_table" in df.columns:                      # studies without quantitative measures stay in the CSV only
        df = df[df["in_table"].astype(str).str.strip().str.lower() == "yes"].reset_index(drop=True)
    lines = []
    for _, r in df.iterrows():
        study = rf"{str(r['label']).replace('&', chr(92) + '&')}~\cite{{{str(r['cite']).replace(';', ',')}}}"
        ctrl = r"\checkmark" if str(r["control"]).strip().lower() != "none" else r"--"
        cells = [CODE2TEX[str(r[c]).strip()] for c in ("sick", "sleepy", "spent", "vigilance", "sleep_circadian")]
        n = "" if pd.isna(r["n"]) else str(r["n"])
        lines.append(" & ".join([study, str(r["exposure_tex"]), n, ctrl] + cells) + r" \\")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (FIG_DIR / "table_evidence_map.tex").write_text(
        "% AUTO-GENERATED by code/main.py from data/evidence_map.csv -- do not edit by hand\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    # Coverage summary used in the text (counts of studies measuring each construct at all)
    summary = {c: int((df[c].isin(["R", "E"])).sum()) for c in ("sick", "sleepy", "spent", "vigilance")}
    summary["sleep_circadian_measured"] = int((df["sleep_circadian"].isin(["R", "E"])).sum())
    summary["n_studies"] = int(len(df))
    print("Evidence-map coverage (studies with a quantitative measure):", summary)
    return df


def paired_sample_size(delta: float, sd: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Participants needed for a two-sided paired t-test (exact, noncentral t; scipy required)."""
    from scipy import stats
    es = delta / sd
    for n in range(3, 2000):
        df_ = n - 1
        tcrit = stats.t.ppf(1 - alpha / 2, df_)
        nc = es * np.sqrt(n)
        achieved = 1 - stats.nct.cdf(tcrit, df_, nc) + stats.nct.cdf(-tcrit, df_, nc)
        if achieved >= power:
            return n
    raise ValueError("no n below 2000 reaches the requested power")


def write_protocol_json() -> None:
    PROTO_DIR.mkdir(parents=True, exist_ok=True)
    (PROTO_DIR / "s3_core_set.json").write_text(json.dumps(core_set(), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------
# Analysis template (used in --selftest only, on SYNTHETIC data)
# ---------------------------------------------------------------------------------------
def xr_attributable_change(df: pd.DataFrame, measure: str):
    """Difference-in-differences mixed model for one construct.

    value ~ condition * time_h + C(shift_type) + hours_awake + (1 + time_h | participant)
    The condition:time_h coefficient is the XR-attributable slope per hour of exposure.
    """
    import statsmodels.formula.api as smf

    d = df[df["measure"] == measure].copy()
    d["xr"] = (d["condition"] == "XR").astype(int)
    model = smf.mixedlm("value ~ xr * time_h + C(shift_type) + hours_awake", d,
                        groups=d["participant_id"], re_formula="~time_h")
    return model.fit(method=["powell", "lbfgs"], reml=True)


def _synthetic_long_data(seed: int = 7, n: int = 24) -> pd.DataFrame:
    """Synthetic data in the core-set schema, for checking that the pipeline runs end to end."""
    rng = np.random.default_rng(seed)
    rows = []
    times = np.arange(0, SHIFT_LEN_H + 1e-9, 0.5)
    for p in range(n):
        shift = "night" if p % 2 else "day"
        # individual wake-up times decouple hours awake from shift type and time-on-task
        awake0 = (16.0 if shift == "night" else 2.0) + rng.normal(0, 1.5)
        b0_kss, b1_kss = rng.normal(0, 0.8), rng.normal(0, 0.06)   # person-level intercept and slope
        b0_fms, b1_fms = rng.normal(0, 0.6), rng.normal(0, 0.08)
        for cond in ("XR", "CONTROL"):
            for tt in times:
                awake = awake0 + rng.normal(0, 0.5) + tt
                kss = 3 + 0.18 * tt + (1.2 if shift == "night" else 0) + (0.12 * tt if cond == "XR" else 0)
                fms = (2.5 * (tt / 1.2) * np.exp(1 - tt / 1.2) if cond == "XR" else 0.0)
                rows.append(dict(participant_id=f"P{p:02d}", condition=cond, shift_type=shift, time_h=tt,
                                 hours_awake=awake, measure="KSS",
                                 value=kss + b0_kss + b1_kss * tt + rng.normal(0, 0.6)))
                rows.append(dict(participant_id=f"P{p:02d}", condition=cond, shift_type=shift, time_h=tt,
                                 hours_awake=awake, measure="FMS",
                                 value=fms + b0_fms + b1_fms * tt + rng.normal(0, 0.8)))
    return pd.DataFrame(rows)


def selftest() -> None:
    import warnings
    import statsmodels.formula.api  # noqa: F401  (import first: statsmodels resets warning filters on import)
    df = _synthetic_long_data()
    for m in ("KSS", "FMS"):
        with warnings.catch_warnings():
            # a variance component near zero is expected with small synthetic samples
            warnings.filterwarnings("ignore", message="The MLE may be on the boundary")
            res = xr_attributable_change(df, m)
            print(f"[selftest, synthetic] {m}: XR x time slope = {res.params['xr:time_h']:.3f} "
                  f"(SE {res.bse['xr:time_h']:.3f}), converged={res.converged}")


# ---------------------------------------------------------------------------------------
# Figure 3: how clock time biases uncontrolled pre-post estimates (model illustration)
# ---------------------------------------------------------------------------------------
XR_TRUE_EFFECT = -1.0   # assumed true XR effect on alertness over 8 h (TPM units), illustrative


def confound_simulation(n_part: int = 20, reps: int = 4000, seed: int = 2027) -> pd.DataFrame:
    """Within-subject XR vs matched control at identical clock times. Each participant's wake time varies
    (N(07:00, 1 h) for day sessions; N(14:30, 1 h) after day sleep for night sessions). Observed change in
    alertness over an 8-h session = TPM drift + XR effect (XR arm only) + N(0, 1.2) noise per arm.
    Returns the mean and 95% range of the pre-post (XR arm only) and difference-in-differences estimates."""
    rng = np.random.default_rng(seed)
    rows = []
    for shift, start, wake_mu in (("day 08:00–16:00", 8.0, 7.0), ("night 22:00–06:00", 22.0, 14.5)):
        pp, did = [], []
        for _ in range(reps):
            wake = rng.normal(wake_mu, 1.0, n_part)
            wake = np.minimum(wake, start - 0.5)
            drift = tpm_alertness(start + SESSION_H, wake) - tpm_alertness(start, wake)
            d_xr = drift + XR_TRUE_EFFECT + rng.normal(0, 1.2, n_part)
            d_ctl = drift + rng.normal(0, 1.2, n_part)
            pp.append(d_xr.mean())
            did.append((d_xr - d_ctl).mean())
        for name, v in (("pre-post, XR only", np.array(pp)), ("difference-in-differences", np.array(did))):
            rows.append(dict(shift=shift, estimator=name, mean=float(v.mean()),
                             lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))))
    return pd.DataFrame(rows)


PLAIN = {"pre-post, XR only": "XR session only (before vs. after)",
         "difference-in-differences": "XR minus matched control"}


def figure3_confound(conf: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(TXT_W, 2.15))
    ax = fig.add_axes([0.06, 0.19, 0.42, 0.68])
    bx = fig.add_axes([0.60, 0.19, 0.38, 0.68])
    starts = np.arange(8.0, 23.01, 0.25)
    for L, col, ls in ((4.0, SPENT, (0, (4, 1.6))), (8.0, INK, "-"), (12.0, SLEEPY, (0, (1.2, 1.2)))):
        d = tpm_alertness(starts + L) - tpm_alertness(starts)
        ax.plot(starts, d, color=col, lw=1.3, ls=ls, label=f"{int(L)} h session")
    ds = np.arange(17.0, 23.01, 0.25)
    d_day = tpm_alertness(ds + 8.0, 14.5) - tpm_alertness(ds, 14.5)
    ax.plot(ds, d_day, color=SICK, lw=1.3, ls=(0, (3, 1, 1, 1)), label="8 h session after day sleep (wake 14:30)")
    ax.legend(fontsize=5.9, frameon=False, loc="lower left", handlelength=2.2)
    ax.axhline(0, color=BASELINE, lw=0.7)
    ax.set_xlim(8, 23.3)
    ax.set_xticks([8, 10, 12, 14, 16, 18, 20, 22])
    ax.set_xticklabels([_hhmm(t) for t in [8, 10, 12, 14, 16, 18, 20, 22]])
    ax.set_xlabel("session start (wake 07:00, no nap)", fontsize=6.5)
    ax.set_ylabel("change in alertness (TPM points)", fontsize=6.5)
    ax.set_title("(a) Drift with no XR effect, by start time and length", fontsize=7.2, color=INK, loc="left",
                 weight="bold")
    # (b) estimates of a true XR effect of -1. A legend identifies the two estimators, so
    # the axis carries only the shift labels and panel (b) stays clear of panel (a).
    shifts = list(dict.fromkeys(conf["shift"]))
    y = 0
    yt, yl = [], []
    for sh in shifts:
        y_first = y
        for est, col, mk in (("pre-post, XR only", SLEEPY, "s"), ("difference-in-differences", SICK, "o")):
            r = conf[(conf["shift"] == sh) & (conf.estimator == est)].iloc[0]
            bx.errorbar(r["mean"], y, xerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], fmt=mk, color=col, ms=3.2,
                        elinewidth=1.0, capsize=1.5, label=PLAIN[est] if y_first == 0 else None)
            bx.text(r.hi + 0.25, y, f"{r['mean']:+.1f}".replace("-", "\u2212"), ha="left", va="center",
                    fontsize=5.7, color=col)
            y -= 1
        yt.append(y_first - 0.5)
        yl.append(sh.replace(" ", "\n", 1))
        y -= 1.8
    bx.axvline(XR_TRUE_EFFECT, color=INK, lw=0.8, ls=(0, (3, 2)))
    bx.text(XR_TRUE_EFFECT - 0.2, 0.9, "true XR effect", ha="right", va="bottom", fontsize=5.7, color=INK)
    bx.legend(fontsize=5.7, frameon=False, loc="lower left", bbox_to_anchor=(-0.015, -0.04),
              handletextpad=0.4, borderpad=0.2, labelspacing=0.3)
    bx.set_yticks(yt)
    bx.set_yticklabels(yl, fontsize=6.0, linespacing=1.2)
    bx.set_ylim(y - 0.2, 1.5)
    bx.set_xlim(-7.5, 2.0)
    bx.set_xlabel("estimated XR effect over 8 h (TPM points)", fontsize=6.5)
    bx.set_title("(b) What each estimator would report", fontsize=7.2, color=INK, loc="left", weight="bold")
    for a in (ax, bx):
        a.grid(color=GRID, lw=0.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=5.9, length=2)
    _save(fig, "fig3_confound")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run the analysis template on synthetic data")
    args = ap.parse_args()
    table_evidence_map()
    drift = tpm_drift_table()
    drift.to_csv(ROOT / "data" / "tpm_drift_8h.csv", index=False, float_format="%.3f")
    d8, d22 = drift.set_index("start_h").loc[[8.0, 22.0]].itertuples()
    print(f"TPM drift over 8 h: start 08:00 -> {d8.drift:+.2f}; start 22:00 -> {d22.drift:+.2f} "
          f"(end {d22.alert_end:.2f}); range {drift.drift.min():+.2f} (start "
          f"{drift.start_h[drift.drift.idxmin()]:.1f} h) to {drift.drift.max():+.2f}")
    # night worker who slept by day: wake 14:30, session 22:00-06:00
    s0, s1 = tpm_alertness(22.0, wake_h=14.5), tpm_alertness(30.0, wake_h=14.5)
    print(f"TPM day-sleep case (wake 14:30): 22:00-06:00 -> {float(s1 - s0):+.2f} (end {float(s1):.2f})")
    try:
        n15, n20 = paired_sample_size(1.0, 1.5), paired_sample_size(1.0, 2.0)
        print(f"Planning (H1, end-of-session KSS, paired t, alpha .05, power .80): 1-point difference -> "
              f"n = {n15} if SD of paired differences = 1.5; n = {n20} if SD = 2.0")
    except ImportError:
        print("scipy not installed: skipping the sample-size note")
    write_protocol_json()
    figure1_s3_model()
    figure2_protocol()
    conf = confound_simulation()
    conf.to_csv(ROOT / "data" / "confound_simulation.csv", index=False, float_format="%.3f")
    print(conf.to_string(index=False))
    figure3_confound(conf)
    print("Wrote:", ", ".join(sorted(p.name for p in FIG_DIR.iterdir())), "and protocol/s3_core_set.json")
    if args.selftest:
        selftest()


if __name__ == "__main__":
    main()
