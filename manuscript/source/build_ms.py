#!/usr/bin/env python3
"""Fill the VEIN manuscript template from results/*.json.

Every printed number is a token @@ID@@ (or a table cell generated here). Each token is
resolved through a curated JSON path (class P), computed from JSON with a stated formula
(class D), or is a code/source constant (class S). Writes manuscript/vein_manuscript.tex.
"""
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
SCR = Path(__file__).resolve().parent   # templates live next to this script
sys.path.insert(0, str(REPO))

# Curated JSON-path resolution. A path is a list of keys; a dict element selects the
# matching list item; "lo"/"hi" after a key ending in "ci95" selects an interval end.
_MISSING = object()


def _select(items: list, selector: dict):
    hits = [x for x in items
            if isinstance(x, dict) and all(x.get(k, _MISSING) == v for k, v in selector.items())]
    if not hits:
        raise KeyError(f"no element matches {selector}")
    if len(hits) > 1:
        raise ValueError(f"selector {selector} is ambiguous ({len(hits)} matches)")
    return hits[0]


def resolve(obj, path: list):
    """Value at a curated path. Raises KeyError, ValueError or TypeError if it does not resolve."""
    cur = obj
    for k, p in enumerate(path):
        if isinstance(p, bool) or isinstance(p, int):
            raise ValueError("positional index not allowed")
        if isinstance(p, dict):
            if not isinstance(cur, list):
                raise TypeError(f"selector {p} applied to a non-list")
            cur = _select(cur, p)
        elif isinstance(p, str):
            after_ci = k > 0 and isinstance(path[k - 1], str) and path[k - 1].endswith("ci95")
            if p in ("lo", "hi") and after_ci:
                if not (isinstance(cur, (list, tuple)) and len(cur) == 2):
                    raise ValueError(f"{p} needs a [lo, hi] pair")
                cur = cur[0] if p == "lo" else cur[1]
            elif isinstance(cur, dict):
                if p not in cur:
                    raise KeyError(p)
                cur = cur[p]
            else:
                raise TypeError(f"key {p!r} applied to a non-dict")
        else:
            raise TypeError(f"unsupported path element {p!r}")
    return cur


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and not (
        isinstance(x, float) and math.isnan(x))


CACHE = {}


def J(name):
    if name not in CACHE:
        CACHE[name] = json.loads((RES / name).read_text())
    return CACHE[name]


FTX = {"event": "FTX_Nov2022"}
SVB = {"event": "USDC_SVB_Mar2023"}
EXTRACTS = ["oct25_hourly", "ftx_hourly", "svb_hourly", "core_daily"]

# ---------------------------------------------------------------- registry
ENTRIES = []          # path-based map entries
MANUAL = []           # class S / D / P manual entries
VALUES = {}           # token -> (printed plain string)
TOKEN_RENDER = {}     # token -> tex string
_ids = set()


def scale(v, fmt):
    if fmt == "pct":
        return v * 100.0
    if fmt == "usd_bn":
        return v / 1e9
    return v


def fmt_plain(x, dec):
    s = f"{x:.{dec}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s


def tex_of(plain, dec, group=True):
    s = plain
    neg = s.startswith("-")
    digits = s.lstrip("-")
    if group and dec == 0 and len(digits) >= 4:
        digits = f"{int(digits):,}".replace(",", "{,}")
    s = ("-" if neg else "") + digits
    if s.startswith("-"):
        return "$-$" + s[1:]
    return s


def add_entry(eid, file, path, fmt, dec, ci=None, value_plain=None, value_raw=None):
    if eid in _ids:
        raise RuntimeError(f"duplicate id {eid}")
    _ids.add(eid)
    ent = {"id": eid, "tex_anchor": "", "printed": value_plain, "fmt": fmt,
           "file": file, "path": path}
    if ci is not None:
        ent["ci_path"] = ci
    ENTRIES.append(ent)
    return ent


def reg_path(eid, file, path, fmt="num", dec=2, ci=None):
    """Register a numeric path-based entry (if new) and return its tex string."""
    if eid in VALUES:
        return VALUES[eid][1]
    raw = resolve(J(file), path)
    if not _is_num(raw):
        raise ValueError(f"{eid}: {file} {path} is not numeric: {raw!r}")
    x = scale(float(raw), fmt)
    plain = fmt_plain(x, dec)
    tex = tex_of(plain, dec)
    if eid.startswith("SEED"):
        tex = tex_of(plain, dec, group=False)
    add_entry(eid, file, path, fmt, dec, ci, value_plain=plain)
    VALUES[eid] = (plain, tex, dec)
    return tex


def reg_manual(eid, cls, printed_plain, dec_tex, file, location, calc, tex=None, group=True):
    if eid in VALUES:
        return VALUES[eid][1]
    t = tex if tex is not None else tex_of(printed_plain, dec_tex, group=group)
    MANUAL.append({"id": eid, "tex_anchor": "", "printed": printed_plain,
                   "source_class": cls, "file": file, "path_or_location": location, "calc": calc})
    VALUES[eid] = (printed_plain, t, dec_tex)
    return t


def reg_string(eid, cls, text, file, location):
    if eid in VALUES:
        return VALUES[eid][1]
    MANUAL.append({"id": eid, "tex_anchor": "", "printed": text, "source_class": cls,
                   "file": file, "path_or_location": location, "calc": "string from JSON"})
    VALUES[eid] = (text, text, 0)
    return text


def san(name):
    return re.sub(r"[^A-Za-z0-9]", "", name).upper()


# ---------------------------------------------------------------- path-based specs
SPEC = []


def S(eid, file, path, fmt="num", dec=2, ci=None):
    SPEC.append((eid, file, path, fmt, dec, ci))


FIN, UNC, OOS = "final_results.json", "uncertainty.json", "oos_r2.json"
REV, REV3, TK = "revision.json", "revision3.json", "topk_sensitivity.json"
MEV, DBD, RES_J = "multievent.json", "data_build.json", "results.json"
COV, ANA, ABD = "coverage.json", "analytics.json", "abduction_lesson.json"

# setup and samples
S("N_ENTITIES", FIN, ["n_entities"], "num", 0)
S("N_FIT_HOURS", FIN, ["n_fit_hours"], "num", 0)
S("N_EVENT_HOURS", FIN, ["n_event_hours"], "num", 0)
S("GRAPH_EDGES", FIN, ["graph_edges"], "num", 0)
S("N_CUSTODIAL", REV, ["edge_type_falsification", "n_custodial_edges"], "num", 0)
S("N_COMPOS", REV, ["edge_type_falsification", "n_composability_edges"], "num", 0)
S("N_SIMS", FIN, ["settings", "n_sims"], "num", 0)
S("SEED_POINT", FIN, ["settings", "seed"], "num", 0)
S("S_STAR_Q", FIN, ["settings", "s_star_quantile"], "num", 2)
S("S_STAR_ROWS", FIN, ["settings", "s_star_window_rows"], "num", 0)
S("BLOCK_LEN", FIN, ["settings", "block_len"], "num", 0)
S("H1_BLOCK", FIN, ["settings", "h1_bootstrap", "block_len"], "num", 0)
S("H1_B", FIN, ["settings", "h1_bootstrap", "B"], "num", 0)
S("MC_NREP", UNC, ["ranking", "mc_error", "n_rep"], "num", 0)
S("MC_NSIMS", UNC, ["ranking", "mc_error", "n_sims"], "num", 0)
S("N_BOOT", UNC, ["settings", "n_boot"], "num", 0)
S("N_SIMS_BOOT", UNC, ["settings", "n_sims"], "num", 0)
S("SEED_BOOT", UNC, ["settings", "seed_boot"], "num", 0)
S("SEED_ATTR", UNC, ["settings", "seed_attr"], "num", 0)
S("Q", UNC, ["settings", "q"], "num", 2)
S("TOPK_MAIN", TK, ["main_k"], "num", 0)
S("TS_B", FIN, ["placebo", "time_shift", "B"], "num", 0)
S("TS_SEED", FIN, ["placebo", "time_shift", "seed"], "num", 0)
S("BLOCK8", OOS, ["bootstrap", "block_len_sensitivity"], "num", 0)
S("ME_FTX_N_FIT", MEV, ["events", FTX, "n_fit_rows"], "num", 0)
S("ME_SVB_N_FIT", MEV, ["events", SVB, "n_fit_rows"], "num", 0)
S("ME_FTX_DAILY_FIT", MEV, ["events", {"event": "FTX_Nov2022"}, "daily_robustness", "n_fit_rows"], "num", 0)
S("ME_SVB_DAILY_FIT", MEV, ["events", {"event": "USDC_SVB_Mar2023"}, "daily_robustness", "n_fit_rows"], "num", 0)
S("ME_FTX_N_EV", MEV, ["events", FTX, "n_event_rows"], "num", 0)
S("ME_FTX_N_ENT", MEV, ["events", FTX, "n_entities"], "num", 0)
S("ME_FTX_N_EDGES", MEV, ["events", FTX, "n_edges"], "num", 0)
S("ME_SVB_N_EV", MEV, ["events", SVB, "n_event_rows"], "num", 0)
S("ME_SVB_N_ENT", MEV, ["events", SVB, "n_entities"], "num", 0)
S("ME_SVB_N_EDGES", MEV, ["events", SVB, "n_edges"], "num", 0)
S("COV_FTX", COV, ["ftx_ext", "panel_tokens", "named_distinct_share_of_touching"], "pct", 1)
S("COV_SVB", COV, ["svb_ext", "panel_tokens", "named_distinct_share_of_touching"], "pct", 1)
S("ME_DAILY_MIN", MEV, ["events", FTX, "daily_robustness", "min_rows_required"], "num", 0)

# data
S("BQ_BILLED_GIB", DBD, ["ledger", "cumulative_billed_gib"], "num", 0)
S("LABELS_OPEN", DBD, ["labels", "open_addresses"], "num", 0)
S("LABELS_PUBLIC", DBD, ["labels", "public_addresses"], "num", 0)
S("LABELS_CONFLICTS", DBD, ["labels", "conflicts"], "num", 0)
S("BASE_ROWS", DBD, ["labels", "base_rows"], "num", 0)
S("DEP_BITGET", DBD, ["labels", "open_per_root_deposit", "Bitget"], "num", 0)
S("DEP_BINANCE", DBD, ["labels", "open_per_root_deposit", "Binance"], "num", 0)
for eid, ent in [("SEED_AAVE", "Aave"), ("SEED_MAKER", "MakerSky"), ("SEED_ETHENA", "Ethena"), ("SEED_LIDO", "Lido")]:
    S(eid, DBD, ["labels", "paper_entities", {"entity": ent}, "seed"], "num", 0)
S("TAU", DBD, ["sweeps", "validation", "oct25_hourly", "default", "params", "tau"], "num", 1)
S("MAX_OUT_CP", DBD, ["sweeps", "validation", "oct25_hourly", "default", "params", "max_out_cp"], "num", 0)
S("H_HOURS", DBD, ["sweeps", "validation", "oct25_hourly", "default", "params", "h_hours"], "num", 0)
S("MIN_SWEEP_USD", DBD, ["sweeps", "validation", "oct25_hourly", "default", "params", "min_sweep_usd"], "num", 0)
S("TAU_TIGHT", DBD, ["sweeps", "validation", "ftx_hourly", "tightened", "params", "tau"], "num", 1)
S("MAX_OUT_CP_TIGHT", DBD, ["sweeps", "validation", "ftx_hourly", "tightened", "params", "max_out_cp"], "num", 0)
S("SWEPT_OCT_BN", DBD, ["sweeps", "per_extract", "oct25_hourly", "swept_usd"], "usd_bn", 1)
S("COV_OCT_PANEL", COV, ["oct25_hourly", "panel_tokens", "named_distinct_share_of_touching"], "pct", 1)
S("COV_MODEL", REV, ["resolution_coverage", "frac_volume_named_both_sides"], "pct", 1)
S("COV_MODEL_TOTAL_BN", REV, ["resolution_coverage", "total_usd"], "usd_bn", 0)
S("USDE_TOL", DBD, ["usde_daily_check", "tolerance"], "pct", 0)
S("USDE_1010", DBD, ["usde_daily", {"day": "2025-10-10"}, "usde_bn"], "num", 2)
S("USDE_1011", DBD, ["usde_daily", {"day": "2025-10-11"}, "usde_bn"], "num", 2)
S("LIDO_GROSS", FIN, ["fit_gross_usd", "Lido"], "usd_bn", 2)
S("ETHENA_GROSS_BN", FIN, ["fit_gross_usd", "Ethena"], "usd_bn", 2)

# explained stress
S("R2_RETAIL", UNC, ["attribution", "r2_in_sample", "retail", "point"], "num", 3)
S("R2C_RETAIL", UNC, ["attribution", "r2_in_sample", "retail", "point_optimism_corrected"], "num", 3)
S("R2C_RETAIL_LO", UNC, ["attribution", "r2_in_sample", "retail", "optimism_corrected_ci95", "lo"], "num", 3,
  ci=["attribution", "r2_in_sample", "retail", "optimism_corrected_ci95"])
S("R2C_RETAIL_HI", UNC, ["attribution", "r2_in_sample", "retail", "optimism_corrected_ci95", "hi"], "num", 3,
  ci=["attribution", "r2_in_sample", "retail", "optimism_corrected_ci95"])
S("OOS_AR_R2", OOS, ["pooled", "ar", "r2_os"], "num", 3, ci=["pooled", "ar", "ci95"])
S("OOS_AR_R2_LO", OOS, ["pooled", "ar", "ci95", "lo"], "num", 3)
S("OOS_AR_R2_HI", OOS, ["pooled", "ar", "ci95", "hi"], "num", 3)
S("OOS_NET_R2", OOS, ["pooled", "network", "r2_os"], "num", 3, ci=["pooled", "network", "ci95"])
S("OOS_NET_R2_LO", OOS, ["pooled", "network", "ci95", "lo"], "num", 3)
S("OOS_NET_R2_HI", OOS, ["pooled", "network", "ci95", "hi"], "num", 3)
S("OOS_AR_MACRO", OOS, ["pooled", "ar", "macro_mean_r2_os"], "num", 3)
S("OOS_NET_MACRO", OOS, ["pooled", "network", "macro_mean_r2_os"], "num", 3)
S("OOS_GAIN_NET", OOS, ["increment_over_ar", "network", "gain"], "pct", 1, ci=["increment_over_ar", "network", "ci95"])
S("OOS_GAIN_NET_LO", OOS, ["increment_over_ar", "network", "ci95", "lo"], "pct", 1)
S("OOS_GAIN_NET_HI", OOS, ["increment_over_ar", "network", "ci95", "hi"], "pct", 1)
S("OOS_GAIN_ARNET", OOS, ["increment_over_ar", "ar_network", "gain"], "pct", 1, ci=["increment_over_ar", "ar_network", "ci95"])
S("OOS_GAIN_ARNET_LO", OOS, ["increment_over_ar", "ar_network", "ci95", "lo"], "pct", 1)
S("OOS_GAIN_ARNET_HI", OOS, ["increment_over_ar", "ar_network", "ci95", "hi"], "pct", 1)
S("OOS_RETAIL_ARNET_VS_AR", OOS, ["by_entity", "retail", "ar_network_vs_ar"], "pct", 1)
S("OOS_COINBASE_ARNET_VS_AR", OOS, ["by_entity", "Coinbase", "ar_network_vs_ar"], "pct", 1)
S("OOS_AAVE_AR", OOS, ["by_entity", "Aave", "ar"], "num", 3)

# attribution
S("MAX_SHARE", UNC, ["attribution", "max_share", "point"], "pct", 1, ci=["attribution", "max_share", "ci95"])
S("MAX_SHARE_LO", UNC, ["attribution", "max_share", "ci95", "lo"], "pct", 1)
S("MAX_SHARE_HI", UNC, ["attribution", "max_share", "ci95", "hi"], "pct", 1)
CHANNELS = {"BB": ("Binance", "Bybit"), "EA": ("Ethena", "Aave"), "EB": ("Ethena", "Binance"),
            "LA": ("Lido", "Aave"), "CB": ("Crypto.com", "Binance"), "MR": ("MakerSky", "retail")}
for P, (I, Jn) in CHANNELS.items():
    sel = {"i": I, "j": Jn}
    S(f"{P}_SHARE", UNC, ["attribution", "channels", sel, "share"], "pct", 1)
    S(f"{P}_ATTR", UNC, ["attribution", "channels", sel, "attribution"], "num", 2)
    S(f"{P}_LO", UNC, ["attribution", "channels", sel, "share_ci95", "lo"], "pct", 1,
      ci=["attribution", "channels", sel, "share_ci95"])
    S(f"{P}_HI", UNC, ["attribution", "channels", sel, "share_ci95", "hi"], "pct", 1,
      ci=["attribution", "channels", sel, "share_ci95"])
    S(f"{P}_PPOS", UNC, ["attribution", "channels", sel, "p_positive"], "num", 2)
S("LEGACY_BB_SHARE", ABD, ["modes", {"abduction": "legacy_zero"}, "binance_to_bybit", "share"], "pct", 1)
S("LEGACY_BB_LOBS", ABD, ["modes", {"abduction": "legacy_zero"}, "bybit_L_observed"], "num", 2)
S("V3_BB_SHARE", ABD, ["modes", {"abduction": "full"}, "binance_to_bybit", "share"], "pct", 1)
S("V3_BB_LOBS", ABD, ["modes", {"abduction": "full"}, "bybit_L_observed"], "num", 2)
for pl in ["BIN", "COI", "BFX"]:
    pass
S("SH_BIN", UNC, ["attribution", "shapley_bybit", "point", "Binance"], "num", 2)
S("SH_COI", UNC, ["attribution", "shapley_bybit", "point", "Coinbase"], "num", 2)
S("SH_BFX", UNC, ["attribution", "shapley_bybit", "point", "Bitfinex"], "num", 2)
S("AS_BB_SD", REV, ["attribution_sensitivity", "Binance->Bybit", "sd"], "pct", 2)

# ranking
S("RANK_BINANCE", UNC, ["ranking", "point", {"entity": "Binance"}, "rank"], "num", 0)
S("RCI_BIN_LO", UNC, ["ranking", "by_entity", "Binance", "rank_ci95", "lo"], "num", 0)
S("RCI_BIN_HI", UNC, ["ranking", "by_entity", "Binance", "rank_ci95", "hi"], "num", 0)
S("P3_RETAIL", UNC, ["ranking", "by_entity", "retail", "p_top3"], "num", 2)
S("P3_MAKER", UNC, ["ranking", "by_entity", "MakerSky", "p_top3"], "num", 2)
S("SP_MEAN", UNC, ["ranking", "spearman_vs_point", "mean"], "num", 3)
S("SP_LO", UNC, ["ranking", "spearman_vs_point", "q025"], "num", 3)
S("SP_HI", UNC, ["ranking", "spearman_vs_point", "q975"], "num", 3)
S("NR_BIN", REV, ["no_retail_ranking", {"entity": "Binance"}, "exported_risk"], "num", 2)
S("NR_CRO", REV, ["no_retail_ranking", {"entity": "Crypto.com"}, "exported_risk"], "num", 2)
S("NR_KRA", REV, ["no_retail_ranking", {"entity": "Kraken"}, "exported_risk"], "num", 2)
S("RANK_ETHENA", UNC, ["ranking", "point", {"entity": "Ethena"}, "rank"], "num", 0)

# diagnostics
S("H1_OBS", FIN, ["H1", "scores", {"model": "observed_onchain"}, "rmse"], "num", 4)
S("H1_GR", FIN, ["H1", "scores", {"model": "estimated_granger"}, "rmse"], "num", 4)
S("H1_PC", FIN, ["H1", "scores", {"model": "estimated_partial_corr"}, "rmse"], "num", 4)
S("H1_N", FIN, ["H1", "scores", {"model": "observed_onchain"}, "n"], "num", 0)
S("H1_GR_DIFF", FIN, ["H1", "bootstrap", "granger", "mean_diff"], "num", 4)
S("H1_GR_LO", FIN, ["H1", "bootstrap", "granger", "ci95", "lo"], "num", 4, ci=["H1", "bootstrap", "granger", "ci95"])
S("H1_GR_HI", FIN, ["H1", "bootstrap", "granger", "ci95", "hi"], "num", 4, ci=["H1", "bootstrap", "granger", "ci95"])
S("H1_PC_DIFF", FIN, ["H1", "bootstrap", "partial_corr", "mean_diff"], "num", 4)
S("H1_PC_LO", FIN, ["H1", "bootstrap", "partial_corr", "ci95", "lo"], "num", 4, ci=["H1", "bootstrap", "partial_corr", "ci95"])
S("H1_PC_HI", FIN, ["H1", "bootstrap", "partial_corr", "ci95", "hi"], "num", 4, ci=["H1", "bootstrap", "partial_corr", "ci95"])
S("H1_LAG_OBS", REV, ["lagged_flow", "observed_wrmse"], "num", 4)
S("H1_LAG_GR", REV, ["lagged_flow", "granger_wrmse"], "num", 4)
S("F_TRUE", FIN, ["falsification", {"model": "true_direction"}, "rmse"], "num", 4)
S("F_REV", FIN, ["falsification", {"model": "reversed_edges"}, "rmse"], "num", 4)
S("F_SYM", FIN, ["falsification", {"model": "symmetric"}, "rmse"], "num", 4)
S("F_RMT_LO", FIN, ["falsification_ci", "reversed_minus_true", "ci95", "lo"], "num", 4,
  ci=["falsification_ci", "reversed_minus_true", "ci95"])
S("F_RMT_HI", FIN, ["falsification_ci", "reversed_minus_true", "ci95", "hi"], "num", 4,
  ci=["falsification_ci", "reversed_minus_true", "ci95"])
S("ET_CUST", REV, ["edge_type_falsification", "reverse_custodial"], "num", 4)
S("ET_COMP", REV, ["edge_type_falsification", "reverse_composability"], "num", 4)
S("ET_TRUE", REV, ["edge_type_falsification", "true"], "num", 4)

# multi-event
S("ME_FTX_ROLL_P", MEV, ["events", FTX, "placebo_rolling", "p_value"], "num", 3)
S("ME_SVB_ROLL_P", MEV, ["events", SVB, "placebo_rolling", "p_value"], "num", 3)
S("ME_FTX_OC_FTX_RLO", MEV, ["events", FTX, "oc_ranking", {"entity": "FTX"}, "rank_ci95", "lo"], "num", 0)
S("ME_FTX_OC_FTX_RHI", MEV, ["events", FTX, "oc_ranking", {"entity": "FTX"}, "rank_ci95", "hi"], "num", 0)
S("ME_FTX_OC_FTX_P3", MEV, ["events", FTX, "oc_ranking", {"entity": "FTX"}, "p_top3"], "num", 2)

# placebos and external validity
S("ROLL_P", FIN, ["placebo", "rolling_temporal", "p_value"], "num", 3)
S("ROLL_N", FIN, ["placebo", "rolling_temporal", "n_windows"], "num", 0)
S("TS_P", FIN, ["placebo", "time_shift", "p_value"], "num", 4)
S("SZ_CONN", FIN, ["placebo", "structural_zero_check", "n_connected_pairs"], "num", 0)
S("SZ_UNCONN", FIN, ["placebo", "structural_zero_check", "n_unconnected_pairs"], "num", 0)
S("EV_CONC", FIN, ["external_validity", "pairwise_concordance"], "num", 2)
S("EV_SEP", FIN, ["external_validity", "separation"], "num", 2)
S("EV_PALL", UNC, ["ranking", "external_validity", "p_all_transmitters_above_absorbers"], "num", 2)
S("EV_MCONC", UNC, ["ranking", "external_validity", "mean_concordance"], "num", 2)

# robustness
S("TK10_SP", TK, ["vs_main", "10", "spearman_common"], "num", 3)
S("TK15_SP", TK, ["vs_main", "15", "spearman_common"], "num", 3)
S("TK10_T3", TK, ["vs_main", "10", "top3_overlap"], "num", 0)
S("TK15_T3", TK, ["vs_main", "15", "top3_overlap"], "num", 0)
for k in ["10", "12", "15"]:
    S(f"TK{k}_CH", TK, ["by_k", k, "top_channels", {"i": "MakerSky", "j": "retail"}, "share"], "pct", 1)
S("RV_MR", FIN, ["confounding_sensitivity", "edges", {"edge": "MakerSky->retail"}, "robustness_value"], "num", 3)
S("RV_NDROP", REV3, ["drop_low_rv", "n_dropped"], "num", 0)
S("RV_DROP_SP", REV3, ["drop_low_rv", "ranking_spearman_vs_base"], "num", 3)
S("LS_MOD", REV3, ["latent_shock", "moderate", "ranking_spearman_vs_base"], "num", 3)
S("LS_STR", REV3, ["latent_shock", "strong", "ranking_spearman_vs_base"], "num", 3)
S("LS_T3", REV3, ["latent_shock", "moderate", "top3_overlap"], "num", 2)
S("RES_SP", FIN, ["resolution_robustness", "spearman"], "num", 3)
S("RES_P", FIN, ["resolution_robustness", "p_value"], "num", 3)
S("RES_N", FIN, ["resolution_robustness", "n_common"], "num", 0)
S("H3_SP", FIN, ["ranking_agreement", "spearman_oc_vs_deltacovar"], "num", 3)

# analytics (daily)

# backtests
S("BT_BTC_KUP", FIN, ["backtests", "BTC", "kupiec", "p_value"], "num", 3)
S("BT_ETH_KUP", FIN, ["backtests", "ETH", "kupiec", "p_value"], "num", 3)
S("BT_BTC_CC", FIN, ["backtests", "BTC", "christoffersen", "p_value_cc"], "num", 3)
S("BT_ETH_CC", FIN, ["backtests", "ETH", "christoffersen", "p_value_cc"], "num", 3)
S("BT_N", FIN, ["backtests", "BTC", "kupiec", "n"], "num", 0)
S("BTD_N", RES_J, ["backtests", "BTC", "kupiec", "n"], "num", 0)
S("BTD_BTC_KUP", RES_J, ["backtests", "BTC", "kupiec", "p_value"], "num", 3)
S("BTD_ETH_KUP", RES_J, ["backtests", "ETH", "kupiec", "p_value"], "num", 3)

# Tier-1/2
ERV = ["entity_resolution_validation"]
S("T1_N", RES_J, ERV + ["n_addresses"], "num", 0)
S("T1_NCEX", RES_J, ERV + ["n_cex_labeled"], "num", 0)
S("T1_BASE", RES_J, ERV + ["tier1_classifier", "base_rate"], "pct", 1)
S("T1_AUC", RES_J, ERV + ["tier1_classifier", "test_auc"], "num", 2)
S("T1_AP", RES_J, ERV + ["tier1_classifier", "test_avg_precision"], "num", 2)
S("T1_PREC", RES_J, ERV + ["tier1_classifier", "precision_at_bestF1"], "num", 2)
S("T1_REC", RES_J, ERV + ["tier1_classifier", "recall_at_bestF1"], "num", 2)
S("T1_VPREC", RES_J, ERV + ["tier1_classifier", "vol_weighted_precision_at_bestF1"], "num", 2)
S("T1_VREC", RES_J, ERV + ["tier1_classifier", "vol_weighted_recall_at_bestF1"], "num", 2)
S("T2_HOM", RES_J, ERV + ["tier2_embedding", "cex_cluster_homogeneity"], "num", 2)


def spec_by_id(eid):
    for s in SPEC:
        if s[0] == eid:
            return s
    return None


def render_spec(eid):
    s = spec_by_id(eid)
    if s is None:
        raise KeyError(eid)
    _, file, path, fmt, dec, ci = s
    return reg_path(eid, file, path, fmt, dec, ci)


# ---------------------------------------------------------------- derived (class D) and constants (class S)
def derived(eid):
    """Return tex for derived numbers, registering manual entries."""
    if eid in VALUES:
        return VALUES[eid][1]
    unc, oos, fin = J(UNC), J(OOS), J(FIN)
    if eid == "R2_MIN":
        r2 = {k: v["point"] for k, v in unc["attribution"]["r2_in_sample"].items()}
        ent, val = min(r2.items(), key=lambda kv: kv[1])
        return reg_manual(eid, "D", fmt_plain(val, 3), 3, UNC,
                          "attribution/r2_in_sample/*/point, minimum", f"min over 15 entities ({ent})")
    if eid == "R2_MIN_ENT":
        r2 = {k: v["point"] for k, v in unc["attribution"]["r2_in_sample"].items()}
        ent = min(r2.items(), key=lambda kv: kv[1])[0]
        return reg_string(eid, "D", ent, UNC, "attribution/r2_in_sample/*/point argmin")
    if eid == "OOS_GAIN_NET_ABS":
        raise KeyError
    if eid == "AAVE_SSE_SHARE":
        sse = {k: v["sse_mean"] for k, v in oos["by_entity"].items()}
        total = sum(sse.values())
        val = 100.0 * sse["Aave"] / total
        return reg_manual(eid, "D", fmt_plain(val, 1), 1, OOS,
                          "by_entity/*/sse_mean; pooled SSE sum",
                          f"100 * by_entity/Aave/sse_mean / sum over 15 entities of sse_mean = {val:.4f}")
    if eid in ("OOS_OTHER_MIN", "OOS_OTHER_MAX"):
        others = {k: 100.0 * v["ar_network_vs_ar"] for k, v in oos["by_entity"].items()
                  if k not in ("retail", "Coinbase")}
        if eid == "OOS_OTHER_MIN":
            k, val = min(others.items(), key=lambda kv: kv[1])
        else:
            k, val = max(others.items(), key=lambda kv: kv[1])
        return reg_manual(eid, "D", fmt_plain(val, 1), 1, OOS,
                          "by_entity/*/ar_network_vs_ar excluding retail and Coinbase",
                          f"{'min' if eid.endswith('MIN') else 'max'} over 13 entities (argmax/argmin {k})")
    if eid in ("PW_MIN_3TO6", "PW_MAX_3TO6"):
        pw = unc["ranking"]["pairwise_top6"]
        names = pw["entities"]
        block = [i for i, n in enumerate(names) if n in ("Bitfinex", "Coinbase", "Kraken", "Crypto.com")]
        vals = [pw["p_row_above_col"][i][j] for i in block for j in block if i != j]
        val = min(vals) if eid.endswith("MIN_3TO6") else max(vals)
        return reg_manual(eid, "D", fmt_plain(val, 2), 2, UNC,
                          "ranking/pairwise_top6/p_row_above_col, off-diagonal entries with row and column in ranks 3-6",
                          f"{'min' if 'MIN' in eid else 'max'} over {len(vals)} off-diagonal cells")
    if eid in ("RV_MIN", "RV_MAX"):
        vals = [e["robustness_value"] for e in fin["confounding_sensitivity"]["edges"]]
        val = min(vals) if eid == "RV_MIN" else max(vals)
        return reg_manual(eid, "D", fmt_plain(val, 3), 3, FIN,
                          "confounding_sensitivity/edges/*/robustness_value",
                          f"{'min' if eid == 'RV_MIN' else 'max'} over {len(vals)} edges")
    if eid == "RECVOL_MAX":
        vals = [J(DBD)["sweeps"]["validation"][x][J(DBD)["sweeps"]["validation"][x]["chosen"]]["recall_volume"]
                for x in EXTRACTS]
        return reg_manual(eid, "D", fmt_plain(100 * max(vals), 2), 2, DBD,
                          "sweeps/validation/*/<chosen>/recall_volume",
                          "100 * max over the four extracts")
    if eid in ("COV_MIN", "COV_MAX"):
        cov = J(COV)
        vals = [cov[x]["panel_tokens"]["named_distinct_share_of_touching"] for x in cov
                if isinstance(cov[x], dict) and "panel_tokens" in cov[x]]
        val = min(vals) if eid == "COV_MIN" else max(vals)
        return reg_manual(eid, "D", fmt_plain(100 * val, 1), 1, COV,
                          "*/panel_tokens/named_distinct_share_of_touching",
                          f"100 * {'min' if eid == 'COV_MIN' else 'max'} over {len(vals)} extracts")
    if eid == "USDE_MAXREL":
        val = max(abs(x["rel_diff"]) for x in J(DBD)["usde_daily"])
        return reg_manual(eid, "D", fmt_plain(100 * val, 2), 2, DBD,
                          "usde_daily/*/rel_diff", "100 * max |rel_diff| over six days")
    if eid == "H3_N":
        return reg_manual(eid, "D", str(len(fin["ranking_agreement"]["entities"])), 0, FIN,
                          "ranking_agreement/entities", "length of the entity list")
    if eid == "TS_FLOOR":
        B = fin["placebo"]["time_shift"]["B"]
        return reg_manual(eid, "D", fmt_plain(1.0 / (B + 1), 4), 4, FIN,
                          "placebo/time_shift/B", f"1/(B+1) with B={B}")
    if eid == "PL_START":
        return reg_manual(eid, "S", "72", 0, "vein/validation.py",
                          "rolling_temporal_placebo: roll=48 (line 366) plus gap=24 (line 366)", "48 + 24")
    # --- class S code constants and parsed strings
    if eid == "RIDGE_ALPHA":
        m = re.search(r"alpha=([0-9.]+)", unc["settings"]["coefficients"])
        return reg_manual(eid, "S", m.group(1), 0, UNC, "settings/coefficients (string)", "parsed alpha",
                          group=False)
    if eid == "PL_STEP":
        return reg_manual(eid, "S", "24", 0, "vein/validation.py", "rolling_temporal_placebo step=24 (line 365)", "code constant")
    if eid == "PL_GAP":
        return reg_manual(eid, "S", "24", 0, "vein/validation.py", "rolling_temporal_placebo gap=24 (line 366)", "code constant")
    if eid == "TS_MIN":
        return reg_manual(eid, "S", "72", 0, "vein/validation.py", "time_shift_placebo min_shift=72 (line 406)", "code constant")
    if eid == "PL_THRESH":
        return reg_manual(eid, "S", "0.10", 2, "vein/validation.py", "rolling_temporal_placebo pass rule p<=0.10 (line 401)", "code constant")
    if eid == "TS_THRESH":
        return reg_manual(eid, "S", "0.05", 2, "vein/validation.py", "time_shift_placebo pass rule p<=0.05 (line 438)", "code constant")
    if eid == "ROLL":
        return reg_manual(eid, "S", "48", 0, "vein/hourly_stress.py", "ROLL = 48 (line 29)", "code constant")
    if eid == "MINP":
        return reg_manual(eid, "S", "6", 0, "vein/hourly_stress.py", "zscore min_periods=6 (line 34)", "code constant")
    if eid == "W_NET":
        return reg_manual(eid, "S", "0.6", 1, "vein/hourly_stress.py", "flow component weight (line 45)", "code constant")
    if eid == "W_TOT":
        return reg_manual(eid, "S", "0.4", 1, "vein/hourly_stress.py", "flow component weight (line 45)", "code constant")
    if eid == "RMSE_EPS":
        return reg_manual(eid, "S", "0.1", 1, "vein/validation.py", "weight |y|+0.1 (line 327)", "code constant")
    if eid == "SD_PERT":
        return reg_manual(eid, "S", "0.15", 2, "run_revision.py", "relative coefficient noise (line 169)", "code constant")
    if eid in ("PREC_ACCEPT", "OVL_MIN"):
        acc = J(DBD)["sweeps"]["validation"]["oct25_hourly"]["acceptance"]
        m = re.search(r"precision >= ([0-9.]+) on >= (\d+)", acc)
        val = m.group(1) if eid == "PREC_ACCEPT" else m.group(2)
        return reg_manual(eid, "S", val, 1 if eid == "PREC_ACCEPT" else 0, DBD,
                          "sweeps/validation/oct25_hourly/acceptance (string)", "parsed acceptance rule")
    if eid in ("SHA_ETHLABELS", "SHA_ETHERSCAN", "SHA_SPELLBOOK"):
        key = {"SHA_ETHLABELS": "eth-labels", "SHA_ETHERSCAN": "etherscan-labels", "SHA_SPELLBOOK": "spellbook"}[eid]
        sha = J(DBD)["labels"]["revisions"][key]
        return reg_string(eid, "S", sha, DBD, f"labels/revisions/{key}")
    if eid.startswith("SH_") and eid.endswith(("_LO", "_HI")):
        player = {"SH_BIN": "Binance", "SH_COI": "Coinbase", "SH_BFX": "Bitfinex"}[eid[:-3]]
        lo_hi = unc["attribution"]["shapley_bybit"]["ci95"][player]
        val = lo_hi[0] if eid.endswith("_LO") else lo_hi[1]
        return reg_manual(eid, "S", fmt_plain(val, 2), 2, UNC,
                          f"attribution/shapley_bybit/ci95/{player}[{0 if eid.endswith('_LO') else 1}]",
                          "string key then position; not expressible as a list path")
    if eid == "PW_RETAIL_MAKER":
        pw = unc["ranking"]["pairwise_top6"]
        i, j = pw["entities"].index("retail"), pw["entities"].index("MakerSky")
        val = pw["p_row_above_col"][i][j]
        return reg_manual(eid, "P", fmt_plain(val, 2), 2, UNC,
                          f"ranking/pairwise_top6/p_row_above_col row retail (index {i}), column MakerSky (index {j})",
                          "nested-list element")
    raise KeyError(f"no derived rule for {eid}")


# ---------------------------------------------------------------- table generators (cells registered)
CELL_N = {"n": 0}


def cell(prefix, file, path, fmt="num", dec=2, ci=None):
    CELL_N["n"] += 1
    eid = f"{prefix}_{CELL_N['n']:04d}"
    return reg_path(eid, file, path, fmt, dec, ci)


def status_label(status, base_name):
    return {"observed_better": "base better", "estimated_better": "alt better",
            "inconclusive": "inconclusive"}.get(status, status)












def tbl_tier0():
    v = J(DBD)["sweeps"]["validation"]
    labels = {"oct25_hourly": "Oct 2025 (hourly)", "ftx_hourly": "FTX (hourly)",
              "svb_hourly": "USDC/SVB (hourly)", "core_daily": "Daily core"}
    out = []
    for x in EXTRACTS:
        ch = v[x]["chosen"]
        base = f"{v[x]['chosen']}"
        pref = f"T0{san(x)}"
        ho = cell(pref, DBD, ["sweeps", "validation", x, "holdout_addresses"], "num", 0)
        tau = cell(pref, DBD, ["sweeps", "validation", x, ch, "params", "tau"], "num", 1)
        ov = cell(pref, DBD, ["sweeps", "validation", x, ch, "overlap"], "num", 0)
        wr = cell(pref, DBD, ["sweeps", "validation", x, ch, "wrong_root"], "num", 0)
        pr = cell(pref, DBD, ["sweeps", "validation", x, ch, "precision"], "num", 2)
        rc_ = cell(pref, DBD, ["sweeps", "validation", x, ch, "recall_count"], "pct", 1)
        rv = cell(pref, DBD, ["sweeps", "validation", x, ch, "recall_volume"], "pct", 1)
        out.append(f"{labels[x]} & {ch} & {tau} & {ho} & {ov} & {wr} & {pr} & {rc_} & {rv} \\\\")
    return "\n".join(out)




def entity_list_text():
    fin = J(FIN)
    names = sorted([r["entity"] for r in fin["oc_covar_ranking"]], key=lambda s: s.lower())
    if len(names) < 2:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]



# ---------------------------------------------------------------- revision R1 additions
# Class D values: computed from JSON by an explicit getter (block-length keys cannot be
# addressed by curated paths, which allow no positional indices).
BM = "benchmark.json"
RET = "retail.json"
COVV2 = "coverage_v2.json"
MULT = "multiplicity.json"
BLK = "blocklen.json"
DEC = "uncertainty_decomposition.json"
CONF = "confounding.json"
ABDL = "abduction_lesson.json"
EPS = {"oct2025": "OCT", "ftx": "FTX", "svb": "SVB"}
EP_LABEL = {"oct2025": "Oct 2025", "ftx": "FTX", "svb": "SVB"}
SPECS = ["S1", "S2", "S3", "S4", "S8", "S9"]

for ep, pref in EPS.items():
    for sp in SPECS:
        base = ["episodes", ep, "cells", sp, "incremental"]
        S(f"BM_{pref}_{sp}_GAIN", BM, base + ["gain"], "pct", 1)
    S(f"BM_{pref}_GAIN", BM, ["episodes", ep, "cells", "S2", "incremental", "gain"], "pct", 1)

# Aliases for the abstract and introduction (AR + network, main specification)

S("OOS_ARNET_R2", OOS, ["pooled", "ar_network", "r2_os"], "num", 3)

# Own lag, spectral radius and coefficient counts
S("SPEC_RHO", UNC, ["coefficients", "spectral_radius_A", "point"], "num", 3)
S("SPEC_RHO_LO", UNC, ["coefficients", "spectral_radius_A", "ci95", "lo"], "num", 3,
  ci=["coefficients", "spectral_radius_A", "ci95"])
S("SPEC_RHO_HI", UNC, ["coefficients", "spectral_radius_A", "ci95", "hi"], "num", 3,
  ci=["coefficients", "spectral_radius_A", "ci95"])
S("N_EDGES", UNC, ["coefficients", "n_edges"], "num", 0)
S("N_EDGES_CI", UNC, ["coefficients", "n_edges_ci_excludes_zero"], "num", 0)
S("RV_NDROP", REV3, ["drop_low_rv", "n_dropped"], "num", 0)
S("RV_DROP_SP", REV3, ["drop_low_rv", "ranking_spearman_vs_base"], "num", 3)
S("LS_MOD", REV3, ["latent_shock", "moderate", "ranking_spearman_vs_base"], "num", 3)
S("LS_STR", REV3, ["latent_shock", "strong", "ranking_spearman_vs_base"], "num", 3)

# Channels, shares, Shapley
S("SH_LOBS", UNC, ["attribution", "shapley_bybit", "L_observed_point"], "num", 2)
S("LEGACY_MAX_SHARE", ABDL, ["modes", {"abduction": "legacy_zero"}, "max_share", "share"], "pct", 0)
S("ES_SP", UNC, ["ranking", "expected_shortfall", "spearman_es_vs_var_point"], "num", 3)
S("FACTOR_PC1", OOS, ["market_factor", "explained_pc1"], "pct", 1)
S("FACTOR_SP", CONF, ["factor_sensitivity", "spearman_point_no_factor_vs_factor"], "num", 3)
S("HOLM_SVB", MULT, ["F1_network_over_ar", "holm_p", "svb"], "num", 3)
S("BH_Q", MULT, ["channels_BH", "q"], "num", 2)
S("CH_M", MULT, ["channels_BH", "m"], "num", 0)
S("MULT_BH_N", MULT, ["channels_BH", "n_rejected"], "num", 0)
S("F2_OCT_REV", MULT, ["F2_falsification", "episodes", "oct2025", "reversed_minus_true", "mean_diff"], "num", 4)
S("F2_OCT_SYM", MULT, ["F2_falsification", "episodes", "oct2025", "symmetric_minus_true", "mean_diff"], "num", 4)

# Coverage (coverage_v2)
for ep, pref in [("oct25", "OCT"), ("ftx", "FTX"), ("svb", "SVB")]:
    S(f"COVV2_{pref}_D1D0", COVV2, ["headline", ep, "D1_over_D0"], "pct", 1)
    S(f"COVV2_{pref}_ND1", COVV2, ["headline", ep, "N_over_D1"], "pct", 1)
    S(f"COVV2_{pref}_ID1", COVV2, ["headline", ep, "I_over_D1_plus_I"], "pct", 1)
    S(f"COVV2_{pref}_PD1", COVV2, ["headline", ep, "P_over_D1"], "pct", 1)

# Hourly analytic checks (main matrix)
S("H_RHO", ANA, ["hourly", "spectral_radius"], "num", 3)
S("P1_RETAIL", UNC, ["ranking", "by_entity", "retail", "p_top1"], "num", 3)
S("SH_HINGE_HOURS", UNC, ["attribution", "shapley_bybit", "propagate", "hinge_active_hours"], "num", 0)
S("H_BOUND_PAIRS", ANA, ["hourly", "prop2_bounds", "n_pairs"], "num", 0)
S("H_VIOL", ANA, ["hourly", "prop2_bounds", "violations_recomputed"], "num", 0)
S("H_TAIL_MEAN", ANA, ["hourly", "tail_inactive_share", "mean"], "num", 4)
S("H_TAIL_MAX", ANA, ["hourly", "tail_inactive_share", "max"], "num", 2)
S("H_MULT_RETAIL", ANA, ["hourly", "multipliers", "infinite_horizon_per_entity", "retail"], "num", 3)
S("H_MULT_BIN", ANA, ["hourly", "multipliers", "infinite_horizon_per_entity", "Binance"], "num", 3)
S("ANA_P", ANA, ["hourly", "exact_subset_timing", "p"], "num", 0)
S("ANA_NEVAL", ANA, ["hourly", "exact_subset_timing", "n_evaluations"], "num", 0)
S("ANA_TIME", ANA, ["hourly", "exact_subset_timing", "seconds"], "num", 2)
S("AN_SUB13", ANA, ["evaluation_counts", {"p": 13}, "subsets"], "num", 0)
S("AN_PERM13", ANA, ["evaluation_counts", {"p": 13}, "permutations"], "num", 0)

# Reproduction gate

# Retail (retail.json)
for ep, pref in EPS.items():
    S(f"RET_{pref}_EX_SP", RET, ["episodes", ep, "comparisons", "exclude_vs_aggregate", "spearman_point"], "num", 3)
    S(f"RET_{pref}_EX_OV", RET, ["episodes", ep, "comparisons", "exclude_vs_aggregate", "top3_point", "overlap"], "num", 0)
    S(f"RET_{pref}_RESTR_SP", RET, ["episodes", ep, "comparisons", "aggregate_restricted_vs_exclude", "spearman_point"], "num", 3)
    S(f"RET_{pref}_RESTR_OV", RET, ["episodes", ep, "comparisons", "aggregate_restricted_vs_exclude", "top3_overlap"], "num", 0)
    S(f"RET_{pref}_SPLIT_SP", RET, ["episodes", ep, "comparisons", "split_vs_aggregate", "spearman_point"], "num", 3)
    S(f"RET_{pref}_SPLIT_OV", RET, ["episodes", ep, "comparisons", "split_vs_aggregate", "top3_point", "overlap"], "num", 0)
    S(f"RET_{pref}_EX_OD", RET, ["episodes", ep, "out_degree_correlation", "exclude", "common_named"], "num", 2)
    S(f"RET_{pref}_AGG_OD", RET, ["episodes", ep, "out_degree_correlation", "aggregate", "common_named"], "num", 2)

# Multi-event top-three probabilities
S("ME_FTX_RET_P3", MEV, ["events", FTX, "oc_ranking", {"entity": "retail"}, "p_top3"], "num", 2)
S("ME_FTX_FTX_P3", MEV, ["events", FTX, "oc_ranking", {"entity": "FTX"}, "p_top3"], "num", 2)
S("ME_FTX_BIN_P3", MEV, ["events", FTX, "oc_ranking", {"entity": "Binance"}, "p_top3"], "num", 2)
S("ME_SVB_RET_P3", MEV, ["events", SVB, "oc_ranking", {"entity": "retail"}, "p_top3"], "num", 2)
S("ME_SVB_BIN_P3", MEV, ["events", SVB, "oc_ranking", {"entity": "Binance"}, "p_top3"], "num", 2)
S("ME_SVB_COI_P3", MEV, ["events", SVB, "oc_ranking", {"entity": "Coinbase"}, "p_top3"], "num", 2)

# Retail ranking and external validity
S("RETAIL_ER", UNC, ["ranking", "point", {"entity": "retail"}, "exported_risk"], "num", 1)
S("RETAIL_ER_LO", UNC, ["ranking", "by_entity", "retail", "exported_risk_ci95", "lo"], "num", 1,
  ci=["ranking", "by_entity", "retail", "exported_risk_ci95"])
S("RETAIL_ER_HI", UNC, ["ranking", "by_entity", "retail", "exported_risk_ci95", "hi"], "num", 1,
  ci=["ranking", "by_entity", "retail", "exported_risk_ci95"])
S("EV_ETHENA", FIN, ["external_validity", "transmitter_scores", "Ethena"], "num", 2)
S("SPEC_CMP_SP", "spec_comparison.json", ["ranking", "spearman_main_vs_submitted"], "num", 3)
S("SPEC_CMP_OV", "spec_comparison.json", ["ranking", "top3_overlap"], "num", 0)

# Channels
S("MR_SHARE", UNC, ["attribution", "channels", {"i": "MakerSky", "j": "retail"}, "share"], "pct", 1)
S("MR_LO", UNC, ["attribution", "channels", {"i": "MakerSky", "j": "retail"}, "share_ci95", "lo"], "pct", 1,
  ci=["attribution", "channels", {"i": "MakerSky", "j": "retail"}, "share_ci95"])
S("MR_HI", UNC, ["attribution", "channels", {"i": "MakerSky", "j": "retail"}, "share_ci95", "hi"], "pct", 1,
  ci=["attribution", "channels", {"i": "MakerSky", "j": "retail"}, "share_ci95"])

S("RCI_MAK_LO", UNC, ["ranking", "by_entity", "MakerSky", "rank_ci95", "lo"], "num", 0, ci=["ranking", "by_entity", "MakerSky", "rank_ci95"])
S("RCI_MAK_HI", UNC, ["ranking", "by_entity", "MakerSky", "rank_ci95", "hi"], "num", 0, ci=["ranking", "by_entity", "MakerSky", "rank_ci95"])

# Shapley (both games, Bybit)
SB = ["attribution", "shapley_bybit"]
for pl, key in [("BIN", "Binance"), ("COI", "Coinbase"), ("BFX", "Bitfinex")]:
    S(f"CL_H_{pl}", UNC, SB + ["clamp_hinge", "point", key], "num", 2)
    S(f"CL_B_{pl}", UNC, SB + ["clamp_linear_beta", "point", key], "num", 2)
    S(f"PR_T_{pl}", UNC, SB + ["propagate", "point", key], "num", 2)
    S(f"PR_L_{pl}", UNC, SB + ["propagate", "linear_point", key], "num", 2)
    S(f"PR_C_{pl}", UNC, SB + ["propagate", "hinge_correction_point", key], "num", 2)
    S(f"PR_S_{pl}", UNC, SB + ["propagate", "source_credit_point", key], "num", 2)
    S(f"PR_I_{pl}", UNC, SB + ["propagate", "intermediary_credit_point", key], "num", 2)

# Decomposition and block length
S("S_STAR_MAKER_VAR", DEC, ["exported_risk_top6", "components", "MakerSky", "s_star_var"], "num", 1)


# ---- class D getters (formulas on JSON; registered as manual entries with the formula stated)
def _sci(x, dec=1):
    m, e = f"{x:.{dec}e}".split("e")
    e = int(e)
    return f"{m}\\times10^{{{e}}}"


def reg_d(eid, file, value, fmt="num", dec=2, location="", calc=""):
    """Register a class-D value (already computed from JSON). Returns the tex string."""
    if eid in VALUES:
        return VALUES[eid][1]
    x = scale(float(value), fmt)
    plain = fmt_plain(x, dec)
    tex = tex_of(plain, dec)
    return reg_manual(eid, "D", plain, dec, file, location, calc, tex=tex)


def reg_sci(eid, file, value, location="", calc=""):
    if eid in VALUES:
        return VALUES[eid][1]
    tex = "$0$" if float(value) == 0.0 else "$" + _sci(float(value)) + "$"
    return reg_manual(eid, "D", f"{float(value):.2e}", 0, file, location, calc, tex=tex)


def d_ci(prefix, file, value, lo, hi, fmt="pct", dec=1, loc=""):
    """'value [lo, hi]' as tex, three class-D entries sharing the prefix."""
    v = reg_d(f"{prefix}_V", file, value, fmt, dec, loc, "point")
    l = reg_d(f"{prefix}_L", file, lo, fmt, dec, loc, "CI lower")
    h = reg_d(f"{prefix}_H", file, hi, fmt, dec, loc, "CI upper")
    return f"{v} [{l}, {h}]"


CELL_D = {"n": 0}


def p_cell(eid, file, value, location, calc, B=2000):
    """Bootstrap p-value cell; a value of zero is printed as below the floor 1/(B+1), never as 0."""
    if float(value) > 0:
        return reg_d(eid, file, value, "num", 3, location, calc)
    floor = 1.0 / (B + 1)
    return reg_manual(eid, "D", "0", 0, file, location, calc + f" (zero: below 1/(B+1) = {floor:.4f}, B={B})",
                      tex="$<0.0005$")


def _cid(prefix):
    CELL_D["n"] += 1
    return f"{prefix}_{CELL_D['n']:04d}"


def bm_gain_cell(prefix, ep, sp, block=12):
    cell_ = J(BM)["episodes"][ep]["cells"][sp]
    inc = cell_.get("incremental")
    if not inc:
        return "--"
    g = inc["gain"]
    ci = inc["ci95"].get(str(block))
    if ci is None:
        return f"{scale(g,'pct'):.1f}"
    return d_ci(_cid(prefix), BM, g, ci[0], ci[1], "pct", 1, f"episodes/{ep}/cells/{sp}/incremental (block {block} h)")


def bm_spearman(ep, sp):
    c = J(BM)["episodes"][ep]["cells"][sp]
    v = c.get("spearman_vs_S2")
    if v is None:
        return "--"
    return reg_d(_cid("BMSP"), BM, v, "num", 2, f"episodes/{ep}/cells/{sp}/spearman_vs_S2", "Spearman vs S2")


def bm_maxshare(ep, sp):
    c = J(BM)["episodes"][ep]["cells"][sp]
    ms = c.get("max_share", {})
    if "point" not in ms:
        return "--"
    p = ms["point"]
    lo, hi = ms["ci95_B200_24h"]
    return d_ci(_cid("BMMS"), BM, p, lo, hi, "pct", 1, f"episodes/{ep}/cells/{sp}/max_share")


def decision_word(sp_val, ov_val):
    if sp_val is None or ov_val is None:
        return "--"
    return "broadly stable" if (sp_val >= 0.8 and ov_val >= 2) else "changes"


def table_env(caption, label, colspec, header, rows, size=r"\small", placement="tbp"):
    """Table in a box that is scaled down only when it is wider than the text (\\fitbox)."""
    body = [r"\begin{lrbox}{\tabbox}" + size, r"\begin{tabular}{" + colspec + "}", r"\toprule", header + r" \\", r"\midrule"]
    body += rows
    body += [r"\bottomrule", r"\end{tabular}", r"\end{lrbox}",
             r"\begin{tableorg}[" + placement + "]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\fitbox", r"\end{tableorg}"]
    return "\n".join(body)


EP_ORDER = ["oct2025", "ftx", "svb"]
SPEC_ORDER = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13"]


def tbl_benchmark():
    b = J(BM)
    labels = dict(b["labels"])
    labels["S1"] = "network only (no own lag)"
    rowsA = []
    for sp in SPEC_ORDER:
        cells_ = [f"{sp}: {labels[sp]}"]
        for ep in EP_ORDER:
            cells_.append(bm_gain_cell("BMA", ep, sp, 12))
        rowsA.append(" & ".join(cells_) + r" \\")
    rowsB = []
    for sp in SPEC_ORDER[1:]:
        cells_ = [f"{sp}: {labels[sp]}"]
        for ep in EP_ORDER:
            sp_cell = bm_spearman(ep, sp)
            ms_cell = bm_maxshare(ep, sp)
            cells_.append(f"{sp_cell}; {ms_cell}")
        rowsB.append(" & ".join(cells_) + r" \\")
    rows = [r"\multicolumn{4}{l}{\textbf{Panel A.} Gain over own-lag AR (\%), 12-hour 95\% interval}\\", r"\midrule"]
    rows += rowsA
    rows += [r"\midrule", r"\multicolumn{4}{l}{\textbf{Panel B.} Spearman with S2; largest channel share (\%) [24-hour 95\% interval]}\\", r"\midrule"]
    rows += rowsB
    return table_env("Out-of-sample benchmark across specifications and episodes. Event hours: 48 (October 2025), 96 (FTX, SVB). Panel A: gain $1-\\mathrm{SSE}/\\mathrm{SSE}_{\\mathrm{AR}}$ over the autoregression of the same panel, with 12-hour block 95\\% intervals; positive gains mean smaller error. Panel B: Spearman correlation of the exported-risk ranking with S2 on the common named entities, and the largest channel share of a target with its 24-hour block 95\\% interval. S8 to S12 are compared with their own panel's autoregression, so their levels are not comparable with S2. ``--'': the autoregression itself (Panel A) or not computed (Panel B).",
                     "tab:benchmark", "@{}lccc@{}", r"Specification & Oct 2025 & FTX 2022 & SVB 2023", rows, size=r"\footnotesize")


def tbl_explained():
    unc = J(UNC)
    r2 = unc["attribution"]["r2_in_sample"]
    order = sorted(r2.keys(), key=lambda e: -r2[e]["point"])
    out = []
    for e in order:
        p = f"T2{san(e)}"
        a = cell(p + "R2", UNC, ["attribution", "r2_in_sample", e, "point"], "num", 3)
        c_pt = cell(p + "O", UNC, ["attribution", "r2_in_sample", e, "point_optimism_corrected"], "num", 3)
        ci_lo = cell(p + "C", UNC, ["attribution", "r2_in_sample", e, "optimism_corrected_ci95", "lo"], "num", 3,
                     ci=["attribution", "r2_in_sample", e, "optimism_corrected_ci95"])
        ci_hi = cell(p + "C", UNC, ["attribution", "r2_in_sample", e, "optimism_corrected_ci95", "hi"], "num", 3,
                     ci=["attribution", "r2_in_sample", e, "optimism_corrected_ci95"])
        ar = cell(p + "A", OOS, ["by_entity", e, "ar"], "num", 3)
        arn = cell(p + "M", OOS, ["by_entity", e, "ar_network"], "num", 3)
        net = cell(p + "N", OOS, ["by_entity", e, "network"], "num", 3)
        name = e.replace("&", "\\&")
        out.append(f"{name} & {a} & {c_pt} [{ci_lo}, {ci_hi}] & {ar} & {arn} & {net} \\\\")
    pa = cell("T2POOL", OOS, ["pooled", "ar", "r2_os"], "num", 3)
    pm = cell("T2POOL", OOS, ["pooled", "ar_network", "r2_os"], "num", 3)
    pn = cell("T2POOL", OOS, ["pooled", "network", "r2_os"], "num", 3)
    out.append("\\midrule")
    out.append(f"Pooled out of sample & -- & -- & {pa} & {pm} & {pn} \\\\")
    return table_env("In-sample explained stress and out-of-sample $R^2$ by entity, October 2025. In-sample $R^2$ is the AR+network fit; the optimism correction is the bootstrap estimate. Out-of-sample $R^2$ is against the mean over the 48 event hours, for the autoregression (AR), the main specification (AR+network) and the network-only model (no own lag).",
                     "tab:explained", "@{}lccccc@{}", r"Entity & In-sample $R^2$ & Optimism-corrected $R^2$ [95\% CI] & OOS $R^2$, AR & OOS $R^2$, AR+network & OOS $R^2$, network only", out, size=r"\footnotesize")


def tbl_ownlag():
    unc = J(UNC)
    pe = unc["coefficients"]["per_entity"]
    order = sorted(pe.keys(), key=lambda e: -pe[e]["rho_point"])
    rows = []
    for e in order:
        n = pe[e]["n_parents"]
        rho = cell("OWN", UNC, ["coefficients", "per_entity", e, "rho_point"], "num", 2)
        rlo = cell("OWN", UNC, ["coefficients", "per_entity", e, "rho_ci95", "lo"], "num", 2,
                   ci=["coefficients", "per_entity", e, "rho_ci95"])
        rhi = cell("OWN", UNC, ["coefficients", "per_entity", e, "rho_ci95", "hi"], "num", 2,
                   ci=["coefficients", "per_entity", e, "rho_ci95"])
        sa = cell("OWN", UNC, ["coefficients", "per_entity", e, "sum_parent_a_point"], "num", 2)
        slo = cell("OWN", UNC, ["coefficients", "per_entity", e, "sum_parent_a_ci95", "lo"], "num", 2,
                   ci=["coefficients", "per_entity", e, "sum_parent_a_ci95"])
        shi = cell("OWN", UNC, ["coefficients", "per_entity", e, "sum_parent_a_ci95", "hi"], "num", 2,
                   ci=["coefficients", "per_entity", e, "sum_parent_a_ci95"])
        ex = cell("OWN", UNC, ["coefficients", "per_entity", e, "n_a_ci_excludes_zero"], "num", 0)
        name = e.replace("&", "\\&")
        rows.append(f"{name} & {n} & {rho} [{rlo}, {rhi}] & {sa} [{slo}, {shi}] & {ex} \\\\")
    return table_env("Own-lag and parent coefficients by entity (main specification). $\\rho_i$ is the own lag; $\\sum_p a_{ip}$ the sum of parent stress coefficients; the last column counts parent coefficients whose 95\\% interval excludes zero. Joint circular-block bootstrap, 24-hour blocks, $B=300$.",
                     "tab:own", "@{}lcccc@{}", r"Entity & Parents & $\rho_i$ [95\% CI] & $\sum_p a_{ip}$ [95\% CI] & $a_{ip}$ excl.\ 0", rows, size=r"\footnotesize")


def tbl_shapley():
    unc = J(UNC)
    sb = unc["attribution"]["shapley_bybit"]
    players = ["Binance", "Coinbase", "Bitfinex"]
    ch, cb, pr = sb["clamp_hinge"], sb["clamp_linear_beta"], sb["propagate"]

    def trio(vals, cis, file_key_path):
        out = []
        for p in players:
            lo, hi = cis[p]
            out.append(d_ci(_cid("SHX"), UNC, vals[p], lo, hi, "num", 2, "attribution/shapley_bybit/" + file_key_path + "/" + p))
        return out

    def point_only(d, file_key_path):
        return [reg_d(_cid("SHP"), UNC, d[p], "num", 2, "attribution/shapley_bybit/" + file_key_path + "/" + p, "point") for p in players]

    rows = []
    rows.append(r"\multicolumn{5}{l}{\textbf{Clamp game} (non-candidates held at $S^{\mathrm{pre}}$)}\\")
    rows.append("Hinge Shapley value $\\phi$ & " + " & ".join(trio(ch["point"], ch["ci95"], "clamp_hinge/point")) + " & " +
                reg_d("SHTOT_CH", UNC, sum(ch["point"][p] for p in players), "num", 2, "clamp_hinge", "sum of players") + r" \\")
    rows.append("Linear coefficient $\\beta_k$ & " + " & ".join(trio(cb["point"], cb["ci95"], "clamp_linear_beta/point")) + " & " +
                reg_d("SHTOT_CB", UNC, sum(cb["point"][p] for p in players), "num", 2, "clamp_linear_beta", "sum of players") + r" \\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{5}{l}{\textbf{Propagation game} (non-candidates propagate the abducted shocks)}\\")
    rows.append("Shapley value $\\phi$ (total) & " + " & ".join(trio(pr["point"], pr["ci95"], "propagate/point")) + " & " +
                reg_d("SHTOT_PT", UNC, sum(pr["point"][p] for p in players), "num", 2, "propagate", "sum of players") + r" \\")
    rows.append("\\quad linear part & " + " & ".join(trio(pr["linear_point"], pr["linear_ci95"], "propagate/linear_point")) + " & -- \\\\")
    rows.append("\\quad hinge correction & " + " & ".join(point_only(pr["hinge_correction_point"], "propagate/hinge_correction_point")) + " & -- \\\\")
    rows.append("\\quad source credit & " + " & ".join(trio(pr["source_credit_point"], pr["source_credit_ci95"], "propagate/source_credit_point")) + " & -- \\\\")
    ic = pr["intermediary_credit_point"]
    icci = pr.get("intermediary_credit_ci95")
    if icci is None:
        rows.append("\\quad intermediary credit & " + " & ".join(point_only(ic, "propagate/intermediary_credit_point")) + " & -- \\\\")
    else:
        rows.append("\\quad intermediary credit & " + " & ".join(trio(ic, icci, "propagate/intermediary_credit_point")) + " & -- \\\\")
    rows.append(r"\midrule")
    rows.append("Observed loss $L_{\\mathrm{obs}}(\\text{Bybit})$ & \\multicolumn{3}{c}{" + reg_d("SHLOBS_T", UNC, sb["L_observed_point"], "num", 2, "L_observed_point", "observed") + "} & -- \\\\")
    return table_env("Two Shapley games for the Bybit loss, in z-score-hours, with 24-hour block 95\\% intervals. Clamp game: every non-candidate is held at its pre-crisis level. Propagation game: non-candidates propagate, so intermediary credit appears. Totals are sums of the three point values. Negative values are discussed in Section~\\ref{subsec:attribution}.",
                     "tab:shapley", "@{}lcccc@{}", r"Quantity & Binance & Coinbase & Bitfinex & Total", rows, size=r"\footnotesize")


def tbl_retail():
    r = J(RET)
    rows = []
    for ep in EP_ORDER:
        block = r["episodes"][ep]
        comp = block["comparisons"]
        name = EP_LABEL[ep]
        agg = block["variants"]["aggregate"]
        mx = agg["max_share_point"]
        rows.append(f"{name} & aggregate (main) & {agg['n_edges'] if 'n_edges' in agg else '--'} & -- & -- & -- & "
                    + d_ci(_cid("RTA"), RET, mx, agg["max_share_ci95"][0], agg["max_share_ci95"][1], "pct", 1,
                           f"episodes/{ep}/variants/aggregate/max_share") + r" & -- \\")
        for v, label, key in [("exclude", "excluded", "exclude_vs_aggregate"),
                              ("exclude_remeasured", "excluded, remeasured", "exclude_remeasured_vs_aggregate"),
                              ("split", "split", "split_vs_aggregate")]:
            c = comp[key]
            vv = block["variants"][v]
            sp = c["spearman_point"]
            lo, hi = c["spearman_boot_ci95"]
            ov = c["top3_point"]["overlap"]
            spc = d_ci(_cid("RTS"), RET, sp, lo, hi, "num", 2, f"episodes/{ep}/comparisons/{key}/spearman")
            mxv = vv["max_share_point"]
            mxc = vv["max_share_ci95"]
            mxcell = d_ci(_cid("RTM"), RET, mxv, mxc[0], mxc[1], "pct", 1, f"episodes/{ep}/variants/{v}/max_share")
            rows.append(f"{name} & {label} & {vv['n_edges']} & {c['n_common']} & {spc} & "
                        f"{reg_d(_cid('RTO'), RET, ov, 'num', 0, f'episodes/{ep}/comparisons/{key}/top3_point/overlap', 'top-3 overlap')}"
                        f" & {mxcell} & {decision_word(sp, ov)} \\\\")
        rs = comp_restr = block["comparisons"][f"aggregate_restricted_vs_exclude"]
        sp = rs["spearman_point"]; ov = rs["top3_overlap"]
        rows.append(f"{name} & restricted aggregate & -- & {rs['n_common']} & "
                    f"{reg_d(_cid('RTR'), RET, sp, 'num', 2, f'episodes/{ep}/comparisons/aggregate_restricted_vs_exclude/spearman_point', 'Spearman')} & "
                    f"{reg_d(_cid('RTRO'), RET, ov, 'num', 0, f'episodes/{ep}/comparisons/aggregate_restricted_vs_exclude/top3_overlap', 'overlap')} & -- & {decision_word(sp, ov)} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    return table_env("Retail treatment. Included (aggregate, main), excluded (retail node, its edges and stress column removed; named stress panels unchanged), excluded and remeasured (retail rows dropped before measurement), and split (retail classes by transfer size and activity). Spearman and top-three overlap compare each variant with the aggregate ranking on the common named entities; the interval is the coefficient bootstrap ($B=200$). Restricted aggregate (diagnostic): the aggregate's exported risk restricted to non-retail targets, compared with the excluded ranking. ``Top-3'' is the top-three overlap. Readings follow the decision rules in the Introduction.",
                     "tab:retail", "@{}llcccccl@{}", r"Episode & Variant & Edges & Named & Spearman [CI] & Top-3 & Max share [CI] & Reading", rows, size=r"\scriptsize")


def tbl_diag():
    m = J(MULT)["F2_falsification"]
    rows = []
    for label, key in [("Reversed minus true", "reversed_minus_true"), ("Symmetric minus true", "symmetric_minus_true")]:
        for ep in EP_ORDER:
            e = m["episodes"][ep][key]
            md = e["mean_diff"]
            lo, hi = e["ci95"]
            raw = e["p_two_sided"]
            mdc = d_ci(_cid("DGX"), MULT, md, lo, hi, "num", 4, f"F2_falsification/episodes/{ep}/{key}")
            rawc = p_cell(_cid("DGP"), MULT, raw, f"F2_falsification/episodes/{ep}/{key}/p_two_sided", "p (floor 1/(B+1))")
            rows.append(f"{label} & {EP_LABEL[ep]} & {mdc} & {rawc} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    return table_env("Graph diagnostics. Difference in squared one-step error between the alternative graph and the ledger graph (negative means the alternative predicts better), with 24-hour block 95\\% intervals and two-sided bootstrap $p$-values. Holm adjustment across the family is in Table~\\ref{tab:mult}. The reversal test changes only the links whose reverse is not present in the ledger graph.",
                     "tab:diag", "@{}llcc@{}", r"Comparison & Episode & Difference [95\% CI] & $p$", rows, size=r"\footnotesize")


def tbl_decomp():
    d = J(DEC)
    ents = d["exported_risk_top6"]["entities"]
    comp = d["exported_risk_top6"]["components"]
    gr = d["exported_risk_graph_range"]
    rows = []
    for e in ents:
        c = comp[e]
        name = e.replace("&", "\\&")
        pt = reg_d(_cid("DCP"), DEC, c["point"], "num", 1, f"exported_risk_top6/components/{e}/point", "exported risk")
        sv = reg_d(_cid("DCS"), DEC, c["shock_var"], "num", 2, f"exported_risk_top6/components/{e}/shock_var", "variance")
        pv = reg_d(_cid("DCV"), DEC, c["parameter_var"], "num", 1, f"exported_risk_top6/components/{e}/parameter_var", "variance")
        ss = reg_d(_cid("DCSS"), DEC, c["s_star_var"], "num", 1, f"exported_risk_top6/components/{e}/s_star_var", "variance")
        g = gr.get(e, {})
        gc = f"{reg_d(_cid('DGM'), DEC, g.get('min', 0.0), 'num', 1, f'exported_risk_graph_range/{e}/min', 'min')} to " \
             f"{reg_d(_cid('DGX2'), DEC, g.get('max', 0.0), 'num', 1, f'exported_risk_graph_range/{e}/max', 'max')}"
        rows.append(f"{name} & {pt} & {sv} & {pv} & {ss} & {gc} \\\\")
    return table_env("Variance decomposition of the exported risk of the six leading entities (October 2025, (z-score-hours)$^2$ for variances). Shock: Monte-Carlo seeds at fixed coefficients. Parameter: coefficient bootstrap net of Monte-Carlo variance. $s^\\ast$: resampled threshold. Graph: range of point estimates across graph constructions (top-$k$ 10 and 15, minimum flow $10^4$ and $10^6$ USD, no Tier-0 labels). Negative variances are read as zero.",
                     "tab:decomp", "@{}lccccc@{}", r"Entity & Exported risk & Shock var. & Parameter var. & $s^\ast$ var. & Graph range", rows, size=r"\footnotesize")


def tbl_blocklen():
    bl = J(BLK)
    cb = bl["coefficient_bootstrap"]
    oo = bl["oos_gain"]
    point = J(UNC)["attribution"]["max_share"]["point"]
    rows = []
    for b in ["6", "12", "24", "48"]:
        c = cb[b]
        mlo, mhi = c["max_share_ci95"]
        mxc = d_ci(_cid("BLM"), BLK, point, mlo, mhi, "pct", 1, f"coefficient_bootstrap/{b}/max_share_ci95")
        pr = c["p_top3_top3"]
        pr_s = ", ".join(f"{k} {reg_d(_cid('BLP'), BLK, pr[k], 'num', 2, f'coefficient_bootstrap/{b}/p_top3_top3/{k}', 'P(top-3)')}" for k in ["retail", "MakerSky", "Coinbase"])
        v = c["shapley_clamp_hinge_ci95"]
        clo, chi = (v["Binance"] if isinstance(v, dict) else v[0])
        bsh = (f"[{reg_d(_cid('BLSL'), BLK, clo, 'num', 2, f'coefficient_bootstrap/{b}/shapley_clamp_hinge_ci95/Binance/lo', 'CI')}, "
               f"{reg_d(_cid('BLSH'), BLK, chi, 'num', 2, f'coefficient_bootstrap/{b}/shapley_clamp_hinge_ci95/Binance/hi', 'CI')}]")
        og = oo[b]
        oc = "--" if og.get("ci95") is None else d_ci(_cid("BLO"), BLK, og["gain"], og["ci95"][0], og["ci95"][1], "pct", 1, f"oos_gain/{b}")
        rows.append(f"{b} h & {mxc} & {pr_s} & {bsh} & {oc} \\\\")
    return table_env("Block-length sensitivity (October 2025). Maximum channel share interval from the coefficient bootstrap ($B=200$); top-three probabilities for retail, MakerSky and Coinbase; Binance's clamp-game interval; and the out-of-sample gain of AR+network over AR. The 48-hour out-of-sample interval has a single block and is not computed.",
                     "tab:blocklen", "@{}lcccc@{}", r"Block & Max share [95\% CI] & $P(\text{top-3})$ & Binance clamp $\phi$ [95\% CI] & OOS gain [95\% CI]", rows, size=r"\footnotesize")


def tbl_mult():
    m = J(MULT)
    rows = []
    f1 = m["F1_network_over_ar"]
    for ep in EP_ORDER:
        e = f1["episodes"][ep]
        raw = reg_d(_cid("MF1"), MULT, e["p_two_sided"], "num", 3, f"F1_network_over_ar/episodes/{ep}/p_two_sided", "raw p")
        holm = reg_d(_cid("MF1H"), MULT, f1["holm_p"][ep], "num", 3, f"F1_network_over_ar/holm_p/{ep}", "Holm p")
        rows.append(f"F1 network over AR & {EP_LABEL[ep]} & {raw} & {holm} \\\\")
    rows.append(r"\midrule")
    f2 = m["F2_falsification"]
    for ep in EP_ORDER:
        for key, lab in [("reversed_minus_true", "reversed"), ("symmetric_minus_true", "symmetric")]:
            raw = p_cell(_cid("MF2"), MULT, f2["episodes"][ep][key]["p_two_sided"], f"F2_falsification/episodes/{ep}/{key}/p_two_sided", "raw p")
            hk = f"{ep}:{key}"
            holm_v = f2["holm_p"][hk]
            holm = p_cell(_cid("MF2H"), MULT, holm_v, f"F2_falsification/holm_p/{hk}", "Holm p")
            rows.append(f"F2 graph diagnostics ({lab}) & {EP_LABEL[ep]} & {raw} & {holm} \\\\")
    rows.append(r"\midrule")
    f3 = m["F3_placebos"]
    for key, lab in [("rolling", "rolling (oct)"), ("rolling", "rolling (FTX)"), ("rolling", "rolling (SVB)")]:
        pass
    for ep_key, lab in [("oct2025", "Oct 2025"), ("ftx", "FTX"), ("svb", "SVB")]:
        raw = reg_d(_cid("MF3"), MULT, f3["rolling"][ep_key]["p_value"], "num", 3, f"F3_placebos/rolling/{ep_key}/p_value", "raw p")
        hv = f3.get("holm_p", {}).get(f"rolling:{ep_key}")
        holm = reg_d(_cid("MF3H"), MULT, hv, "num", 3, f"F3_placebos/holm_p/rolling:{ep_key}", "Holm p") if hv is not None else "--"
        rows.append(f"F3 rolling placebo & {lab} & {raw} & {holm} \\\\")
    raw = reg_d(_cid("MF3T"), MULT, f3["time_shift"]["p_value"], "num", 3, "F3_placebos/time_shift/p_value", "raw p")
    hv = f3.get("holm_p", {}).get("timeshift:oct2025")
    holm = reg_d(_cid("MF3TH"), MULT, hv, "num", 3, "F3_placebos/holm_p/timeshift:oct2025", "Holm p") if hv is not None else "--"
    rows.append(f"F3 time-shift placebo & Oct 2025 & {raw} & {holm} \\\\")
    return table_env("Multiplicity families. Two-sided bootstrap $p$-values (a value of zero is reported as below the floor $1/(B+1)=0.0005$ for $B=2000$) and Holm adjustment within each family: F1 has three episodes, F2 has six graph tests, F3 has four placebo tests. The Benjamini--Hochberg channel selection is in the text.",
                     "tab:mult", "@{}llcc@{}", r"Family & Test & Raw $p$ & Holm $p$", rows, size=r"\footnotesize")


def tbl_coverage():
    cv = J(COVV2)
    rows = []
    for ep, lab in [("oct25", "Oct 2025"), ("ftx", "FTX 2022"), ("svb", "SVB 2023")]:
        full = cv["episodes"][ep]["full"]
        d0 = reg_d(_cid("CVD0"), COVV2, full["D0_usd"], "usd_bn", 0, f"episodes/{ep}/full/D0_usd", "USD bn")
        d1 = reg_d(_cid("CVD1"), COVV2, full["D1_usd"], "usd_bn", 0, f"episodes/{ep}/full/D1_usd", "USD bn")
        r = full["ratios"]
        d1d0 = reg_d(_cid("CVR1"), COVV2, r["D1_over_D0"], "pct", 1, f"episodes/{ep}/full/ratios/D1_over_D0", "ratio")
        ndd = reg_d(_cid("CVRN"), COVV2, r["N_over_D1"], "pct", 1, f"episodes/{ep}/full/ratios/N_over_D1", "ratio")
        fit_nd = cv["episodes"][ep]["fit"]["N_usd"] / cv["episodes"][ep]["fit"]["D1_usd"]
        ev_nd = cv["episodes"][ep]["event"]["N_usd"] / cv["episodes"][ep]["event"]["D1_usd"]
        fn = reg_d(_cid("CVFN"), COVV2, fit_nd, "pct", 1, f"episodes/{ep}/fit N_usd/D1_usd", "ratio")
        en = reg_d(_cid("CVEN"), COVV2, ev_nd, "pct", 1, f"episodes/{ep}/event N_usd/D1_usd", "ratio")
        idd = reg_d(_cid("CVI"), COVV2, r["I_over_D1_plus_I"], "pct", 1, f"episodes/{ep}/full/ratios/I_over_D1_plus_I", "ratio")
        pdd = reg_d(_cid("CVP"), COVV2, r["P_over_D1"], "pct", 1, f"episodes/{ep}/full/ratios/P_over_D1", "ratio")
        rows.append(f"{lab} & {d0} & {d1d0} & {d1} & {ndd} & {fn} / {en} & {idd} & {pdd} \\\\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{2}{l}{\emph{October 2025, by entity type}} & \emph{Volume (USD bn)} & \emph{Named (\%)} & \emph{Unlabelled (\%)} \\")
    bt = cv["episodes"]["oct25"]["full"]["by_type"]
    for key, lab in [("cex", "CEX"), ("custodian", "Custodians (Copper, Ceffu)"), ("defi", "DeFi (Aave, MakerSky, Ethena, Lido)"), ("retail", "Retail classes (unlabelled)")]:
        vol = reg_d(_cid("CVT"), COVV2, bt[key]["volume_usd"], "usd_bn", 0, f"episodes/oct25/full/by_type/{key}/volume_usd", "USD bn")
        sn = reg_d(_cid("CVTN"), COVV2, bt[key]["share_named_counterparty"], "pct", 1, f"episodes/oct25/full/by_type/{key}/share_named_counterparty", "share")
        su = reg_d(_cid("CVTU"), COVV2, bt[key]["share_unlabelled_counterparty"], "pct", 1, f"episodes/oct25/full/by_type/{key}/share_unlabelled_counterparty", "share")
        rows.append(f"\\multicolumn{{2}}{{l}}{{{lab}}} & {vol} & {sn} & {su} \\\\")
    return table_env("Coverage within each extract (panel tokens; USD). Symbols as in Section~\\ref{subsec:coverage}; $N/D_1$ is for the full window, with the fit and event windows in the next column. Lower block: October 2025 by entity type (volume touching the type in USD bn; share whose counterparty is named or unlabelled). Within-extract measures, not coverage of the financial system.",
                     "tab:coverage", "@{}lccccccc@{}", r"Episode & $D_0$ (USD bn) & $D_1/D_0$ & $D_1$ (USD bn) & $N/D_1$ & $N/D_1$ fit / event & $I/(D_1+I)$ & $P/D_1$", rows, size=r"\footnotesize")


def tbl_labels():
    db = J(DBD)
    rev = db["labels"]["revisions"]
    dates = db["labels"].get("commit_dates", {})
    rows = []
    for key, lab in [("eth-labels", "eth-labels (MIT)"), ("etherscan-labels", "etherscan-labels (MIT)"), ("spellbook", "Dune Spellbook CEX list (BUSL 1.1; not redistributed)")]:
        sha = rev[key]
        dt_ = dates.get(key, "--") if isinstance(dates, dict) else "--"
        rows.append(f"{lab} & \\texttt{{{sha[:12]}}} & {dt_[:10] if isinstance(dt_, str) else dt_} \\\\")
    return table_env("Label sources, pinned commits and commit dates (UTC). Commit dates are the committer dates recorded at build time; the full commit hashes are in the data record.",
                     "tab:labels", "@{}lll@{}", r"Source & Commit (first 12 characters) & Commit date", rows, size=r"\footnotesize")


def tbl_ident():
    a = J(ANA)["hourly"]["shapley_identities"]
    rows = []
    for t in a["targets"]:
        perm = t.get("max_abs_diff_subsets_vs_permutations")
        pc = reg_sci(_cid("IDP"), ANA, perm, "shapley_identities/targets", "max abs diff") if perm is not None else "n/a"
        cs = reg_sci(_cid("IDC"), ANA, t["max_abs_diff_closed_vs_subsets"], "shapley_identities/targets", "max abs diff")
        ef = reg_sci(_cid("IDE"), ANA, t["efficiency_residual"], "shapley_identities/targets", "efficiency residual")
        rows.append(f"{t['target']} & {t['p']} & {cs} & {ef} & {pc} \\\\")
    return table_env("Shapley identities on the hourly main matrix (observed October deviation path). Closed-form walk sum against exact subset enumeration; efficiency residual of the subset values; subset against permutation enumeration (players up to seven).",
                     "tab:ident", "@{}lcccc@{}", r"Target & Players $p$ & Closed form vs subsets & Efficiency & Subsets vs permutations", rows, size=r"\footnotesize")


def tbl_channels():
    unc = J(UNC)
    chans = unc["attribution"]["channels"]
    rows = []
    for idx, c in enumerate(chans):
        i, j = c["i"], c["j"]
        sel = {"i": i, "j": j}
        typ = "named$\\to$named" if (i != "retail" and j != "retail") else ("$\\to$retail" if j == "retail" else "retail$\\to$")
        if i == "retail" and j != "retail":
            typ = "retail$\\to$"
        attr = cell("CH", UNC, ["attribution", "channels", sel, "attribution"], "num", 2)
        sh = cell("CH", UNC, ["attribution", "channels", sel, "share"], "pct", 1)
        lo = cell("CH", UNC, ["attribution", "channels", sel, "share_ci95", "lo"], "pct", 1,
                  ci=["attribution", "channels", sel, "share_ci95"])
        hi = cell("CH", UNC, ["attribution", "channels", sel, "share_ci95", "hi"], "pct", 1,
                  ci=["attribution", "channels", sel, "share_ci95"])
        pp = cell("CH", UNC, ["attribution", "channels", sel, "p_positive"], "num", 2)
        rows.append(f"{i}$\\to${j} & {typ} & {attr} & {sh} & [{lo}, {hi}] & {pp} \\\\")
    return table_env("Counterfactual channels with full abduction (October 2025). Attribution in z-score-hours; share of the target's realised loss; 24-hour block interval of the share; and the bootstrap probability that the attribution is positive. The ten largest channels by share are selected for reporting; the Benjamini--Hochberg test in the text covers all ordered pairs.",
                     "tab:channels", "@{}llcccc@{}", r"Channel & Type & Attribution & Share & Share 95\% CI & $P(>0)$", rows, size=r"\footnotesize")


def tbl_rank():
    unc = J(UNC)
    pts = sorted(unc["ranking"]["point"], key=lambda p: p["rank"])
    rows = []
    for p in pts:
        e = p["entity"]
        sel = {"entity": e}
        rk = cell("RK", UNC, ["ranking", "point", sel, "rank"], "num", 0)
        er = cell("RK", UNC, ["ranking", "point", sel, "exported_risk"], "num", 1)
        rl = cell("RK", UNC, ["ranking", "by_entity", e, "exported_risk_ci95", "lo"], "num", 1,
                  ci=["ranking", "by_entity", e, "exported_risk_ci95"])
        rh = cell("RK", UNC, ["ranking", "by_entity", e, "exported_risk_ci95", "hi"], "num", 1,
                  ci=["ranking", "by_entity", e, "exported_risk_ci95"])
        kl = cell("RK", UNC, ["ranking", "by_entity", e, "rank_ci95", "lo"], "num", 0)
        kh = cell("RK", UNC, ["ranking", "by_entity", e, "rank_ci95", "hi"], "num", 0)
        p1 = cell("RK", UNC, ["ranking", "by_entity", e, "p_top1"], "num", 2)
        p3 = cell("RK", UNC, ["ranking", "by_entity", e, "p_top3"], "num", 2)
        name = e.replace("&", "\\&")
        rows.append(f"{rk} & {name} & {er} & [{rl}, {rh}] & [{kl}, {kh}] & {p1} & {p3} \\\\")
    p1r = cell("RK", UNC, ["ranking", "by_entity", "retail", "p_top1"], "num", 3)
    return table_env("Exported risk and rank under the main specification (October 2025; z-score-hours). Rank and probability intervals from the coefficient bootstrap ($B=300$, 500 paths per replicate). Probabilities are shown to two decimals (resolution $1/300$) and are read as resolved at 0.9 or more. Retail's $P(\\text{rank }1)$ is " + p1r + ", shown as 0.90, and is not resolved.",
                     "tab:rank", "@{}rlcccccc@{}", r"Point rank & Entity & Exported risk & Exported risk 95\% CI & Rank 95\% CI & $P(\text{rank }1)$ & $P(\text{top }3)$", rows, size=r"\footnotesize")


def tbl_abduction():
    rows = []
    sel = {"i": "Binance", "j": "Bybit"}
    rows.append("zero-shock & " + cell("ABD", ABD, ["modes", {"abduction": "legacy_zero"}, "bybit_L_observed"], "num", 2) + " & "
                + cell("ABD", ABD, ["modes", {"abduction": "legacy_zero"}, "binance_to_bybit", "attribution"], "num", 2) + " & "
                + cell("ABD", ABD, ["modes", {"abduction": "legacy_zero"}, "binance_to_bybit", "share"], "pct", 1) + r" \\")
    rows.append("full & " + cell("ABD", ABD, ["modes", {"abduction": "full"}, "bybit_L_observed"], "num", 2) + " & "
                + cell("ABD", ABD, ["modes", {"abduction": "full"}, "binance_to_bybit", "attribution"], "num", 2) + " & "
                + cell("ABD", ABD, ["modes", {"abduction": "full"}, "binance_to_bybit", "share"], "pct", 1) + r" \\")
    return table_env("Binance to Bybit under zero-shock and full abduction. Attribution and observed loss in z-score-hours. The full-abduction value is the one reported.",
                     "tab:abduction", "@{}lccc@{}", r"Abduction & $L_{\mathrm{obs}}$ & Attribution & Share", rows, size=r"\footnotesize")


TABLES = {
    "TBL_BENCHMARK": tbl_benchmark, "TBL_EXPLAINED": tbl_explained, "TBL_OWNLAG": tbl_ownlag,
    "TBL_SHAPLEY": tbl_shapley, "TBL_RETAIL": tbl_retail, "TBL_DIAG": tbl_diag, "TBL_DECOMP": tbl_decomp,
    "TBL_BLOCKLEN": tbl_blocklen, "TBL_MULT": tbl_mult, "TBL_COVERAGE": tbl_coverage, "TBL_LABELS": tbl_labels,
    "TBL_IDENT": tbl_ident, "TBL_CHANNELS": tbl_channels, "TBL_RANK": tbl_rank, "TBL_ABDUCTION": tbl_abduction,
    "TBL_TIER0": tbl_tier0,
}



# ---- remaining derived values (class D), resolved on demand by extra_token()
_EP_OF = {"OCT": "oct2025", "FTX": "ftx", "SVB": "svb"}


def _bm_field(pref, sp, field):
    ep = _EP_OF[pref]
    inc = J(BM)["episodes"][ep]["cells"][sp]["incremental"]
    if field == "GAIN":
        return inc["gain"], "pct", 1
    ci = inc["ci95"]["12"]
    return (ci[0] if field == "LO" else ci[1]), "pct", 1


def _no_tier0_spearman():
    unc = J(UNC)
    main = {p["entity"]: p["exported_risk"] for p in unc["ranking"]["point"]}
    nt = J(DEC)["graph_variants"]["no_tier0"]["E"]
    names = sorted(main)
    import numpy as _np
    a = _np.array([main[n] for n in names]); b = _np.array([nt[n] for n in names])
    ra = _np.argsort(_np.argsort(a)); rb = _np.argsort(_np.argsort(b))
    return float(_np.corrcoef(ra, rb)[0, 1])


def _ratio_stats():
    pairs = J(ANA)["hourly"]["prop2c_tightness"]["pairs_nonzero_interval"]
    import numpy as _np
    r = _np.array([p["D"] / p["c"] for p in pairs if abs(p["c"]) > 1e-12])
    return float(_np.median(r)), float(_np.percentile(r, 25)), float(_np.percentile(r, 75))


def extra_token(eid):
    m = re.fullmatch(r"BM_(OCT|FTX|SVB)(?:_(S\d+))?_(GAIN|LO|HI)", eid)
    if m:
        pref, sp, field = m.group(1), m.group(2) or "S2", m.group(3)
        v, fmt, dec = _bm_field(pref, sp, field)
        return reg_d(eid, BM, v, fmt, dec, f"episodes/{_EP_OF[pref]}/cells/{sp}/incremental", f"{field} (12-hour blocks)")
    uc = J(UNC)
    if eid in ("N_BIDIR", "N_REVERSED"):
        edges = uc["coefficients"]["edges"]
        pairs_ = {(e["parent"], e["child"]) for e in edges}
        bidir = sum(1 for (p, c) in pairs_ if (c, p) in pairs_)
        val = bidir if eid == "N_BIDIR" else len(pairs_) - bidir
        return reg_d(eid, UNC, val, "num", 0, "coefficients/edges", "count of edges with and without a reverse edge")
    if eid == "N_RHO_CI":
        pe = uc["coefficients"]["per_entity"]
        n = sum(1 for e in pe.values() if e["rho_ci95"][0] > 0 or e["rho_ci95"][1] < 0)
        return reg_d(eid, UNC, n, "num", 0, "coefficients/per_entity/rho_ci95", "count of intervals excluding zero")
    if eid == "N_LOW_R2":
        r2 = uc["attribution"]["r2_in_sample"]
        n = sum(1 for v in r2.values() if v["point_optimism_corrected"] < 0.05)
        return reg_d(eid, UNC, n, "num", 0, "attribution/r2_in_sample/point_optimism_corrected", "count below 0.05")
    if eid in ("BYBIT_NPAR", "RETAIL_NPAR"):
        ent = "Bybit" if eid == "BYBIT_NPAR" else "retail"
        return reg_d(eid, UNC, uc["coefficients"]["per_entity"][ent]["n_parents"], "num", 0, f"coefficients/per_entity/{ent}/n_parents", "parent count")
    cv = J(CONF)["cinelli_hazlett"]["own_lag_1__factor_0"]
    if eid == "RV_MED":
        return reg_d(eid, CONF, cv["rv_median"], "num", 3, "cinelli_hazlett/own_lag_1__factor_0/rv_median", "median robustness value")
    if eid == "RV_MED_PCT":
        return reg_d(eid, CONF, cv["rv_median"], "pct", 1, "cinelli_hazlett/own_lag_1__factor_0/rv_median", "100 x median RV")
    if eid in ("RV_IQR_LO", "RV_IQR_HI"):
        k = 0 if eid.endswith("LO") else 1
        return reg_d(eid, CONF, cv["rv_iqr"][k], "num", 3, "cinelli_hazlett/own_lag_1__factor_0/rv_iqr", "interquartile bound")
    if eid in ("RV_MR", "RV_MR_T"):
        top = [t for t in cv["top_by_abs_t"] if t["edge"] == "MakerSky->retail"][0]
        if eid == "RV_MR":
            return reg_d(eid, CONF, top["robustness_value"], "num", 3, "cinelli_hazlett/top_by_abs_t/MakerSky->retail", "robustness value")
        return reg_d(eid, CONF, top["t_stat"], "num", 2, "cinelli_hazlett/top_by_abs_t/MakerSky->retail", "t statistic")
    if eid == "LS_MOD_OV":
        ov = J(REV3)["latent_shock"]["moderate"]["top3_overlap"]
        return reg_d(eid, REV3, round(3 * ov), "num", 0, "latent_shock/moderate/top3_overlap", "overlap count (fraction x 3)")
    if eid in ("SH_TOT_CLAMP", "SH_TOT_PROP"):
        d = uc["attribution"]["shapley_bybit"]["clamp_hinge" if eid.endswith("CLAMP") else "propagate"]["point"]
        return reg_d(eid, UNC, sum(d.values()), "num", 2, "shapley_bybit", "sum of the three players")
    if eid in ("PA_INT_BIN", "PA_INT_KRA"):
        p = "Binance" if eid.endswith("BIN") else "Kraken"
        pa = uc["attribution"]["shapley_bybit"]["propagate_all_parents"]
        v = reg_d(eid + "_V", UNC, pa["intermediary_credit_point"][p], "num", 2, f"propagate_all_parents/intermediary_credit_point/{p}", "point")
        lo = reg_d(eid + "_L", UNC, pa["intermediary_credit_ci95"][p][0], "num", 2, f"propagate_all_parents/intermediary_credit_ci95/{p}", "CI lower")
        hi = reg_d(eid + "_H", UNC, pa["intermediary_credit_ci95"][p][1], "num", 2, f"propagate_all_parents/intermediary_credit_ci95/{p}", "CI upper")
        return f"{v} [{lo}, {hi}]"
    if eid in ("RETAIL_GROSS", "TOP_NAMED_GROSS"):
        g = J(FIN)["fit_gross_usd"]
        val = g["retail"] if eid == "RETAIL_GROSS" else max(v for k, v in g.items() if k != "retail")
        return reg_d(eid, FIN, val, "usd_bn", 0, "fit_gross_usd", "fit-window gross flow, USD bn")
    if eid == "RET_CONS_MAX":
        vals = [J(RET)["episodes"][e]["conservation"]["max_rel_diff"] for e in EP_ORDER]
        return reg_sci(eid, RET, max(vals), "episodes/*/conservation/max_rel_diff", "max over episodes")
    if eid in ("FACTOR_SP_LO", "FACTOR_SP_HI"):
        k = 0 if eid.endswith("LO") else 1
        return reg_d(eid, CONF, J(CONF)["factor_sensitivity"]["spearman_draws_ci95"][k], "num", 3, "factor_sensitivity/spearman_draws_ci95", "CI bound")
    if eid in ("FACTOR_MAXSH", "FACTOR_MAXSH_NO"):
        key = "attribution_factor" if eid == "FACTOR_MAXSH" else "attribution_no_factor"
        return reg_d(eid, CONF, J(CONF)["factor_sensitivity"][key]["top_channels"][0]["share"], "pct", 1, f"factor_sensitivity/{key}/top_channels", "largest share")
    if eid in ("BL_MAX_6_LO", "BL_MAX_6_HI", "BL_MAX_24_LO", "BL_MAX_24_HI", "BL_MAX_48_LO", "BL_MAX_48_HI"):
        b = eid.split("_")[2]
        k = 0 if eid.endswith("LO") else 1
        return reg_d(eid, BLK, J(BLK)["coefficient_bootstrap"][b]["max_share_ci95"][k], "pct", 1, f"coefficient_bootstrap/{b}/max_share_ci95", "CI bound")
    if eid in ("F2_OCT_REV_LO", "F2_OCT_REV_HI"):
        k = 0 if eid.endswith("LO") else 1
        return reg_d(eid, MULT, J(MULT)["F2_falsification"]["episodes"]["oct2025"]["reversed_minus_true"]["ci95"][k], "num", 4, "F2_falsification/episodes/oct2025/reversed_minus_true/ci95", "CI bound")
    if eid in ("NOT0_EDGES", "NOT0_MAXSH", "NOT0_SP"):
        nt = J(DEC)["graph_variants"]["no_tier0"]
        if eid == "NOT0_EDGES":
            return reg_d(eid, DEC, nt["n_edges"], "num", 0, "graph_variants/no_tier0/n_edges", "edge count")
        if eid == "NOT0_MAXSH":
            return reg_d(eid, DEC, nt["max_share"], "pct", 1, "graph_variants/no_tier0/max_share", "max share")
        return reg_d(eid, DEC, _no_tier0_spearman(), "num", 3, "graph_variants/no_tier0/E vs ranking/point", "Spearman, all 15 entities")
    mcov = re.fullmatch(r"COVN_(OCT|FTX|SVB)_(FIT|EV)", eid)
    if mcov:
        ep_ = {"OCT": "oct25", "FTX": "ftx", "SVB": "svb"}[mcov.group(1)]
        part = "fit" if mcov.group(2) == "FIT" else "event"
        cvb = J(COVV2)["episodes"][ep_][part]
        return reg_d(eid, COVV2, cvb["N_usd"] / cvb["D1_usd"], "pct", 1, f"episodes/{ep_}/{part}/N_usd / D1_usd", "named-to-named share of entity-touching volume")
    if eid == "P3_RETAIL3":
        return reg_d(eid, UNC, J(UNC)["ranking"]["by_entity"]["retail"]["p_top3"], "num", 3, "ranking/by_entity/retail/p_top3", "probability")
    if eid in ("PW_RET_MIN", "PW_NAMED_MAX"):
        pw = J(UNC)["ranking"]["pairwise_top6"]
        names_ = pw["entities"]; M_ = pw["p_row_above_col"]
        named_ = [n for n in names_ if n != "retail"]
        if eid == "PW_RET_MIN":
            r_ = names_.index("retail")
            val_ = min(M_[r_][names_.index(n)] for n in named_)
            return reg_d(eid, UNC, val_, "num", 2, "ranking/pairwise_top6/p_row_above_col (retail row)", "minimum over five named entities")
        val_ = max(M_[names_.index(a)][names_.index(b)] for a in named_ for b in named_ if a != b)
        return reg_d(eid, UNC, val_, "num", 2, "ranking/pairwise_top6/p_row_above_col (named cells)", "maximum off-diagonal among named entities")
    hr = J(ANA)["hourly"]
    if eid == "H_EXACT_PAIRS":
        c = hr["prop2c_tightness"]["counts"]
        return reg_d(eid, ANA, c["at_multiplier"] + c["at_bound"] + c["interior"], "num", 0, "hourly/prop2c_tightness/counts", "pairs with non-degenerate interval")
    if eid in ("H_RATIO_MED", "H_RATIO_Q1", "H_RATIO_Q3"):
        med, q1, q3 = _ratio_stats()
        val = {"H_RATIO_MED": med, "H_RATIO_Q1": q1, "H_RATIO_Q3": q3}[eid]
        return reg_d(eid, ANA, val, "num", 2, "hourly/prop2c_tightness/pairs_nonzero_interval (D/c)", "ratio of tail effect to multiplier")
    if eid == "H_RHO_SUB":
        import numpy as _np
        from vein import analytics as _an
        A_ = _an.load_hourly_scm(RES / "hourly_scm_export.json")["A"]
        val = max(_an.spectral_radius(_np.delete(_np.delete(A_, i, 0), i, 1)) for i in range(A_.shape[0]))
        return reg_d(eid, "hourly_scm_export.json", val, "num", 3, "scm_coefficients (A with rho on the diagonal)",
                     "max over i of the spectral radius of A without row and column i")
    return resp_token(eid)


_LATEX_ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
              "_": r"\_", "%": r"\%", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
              "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}


def latex_escape(s):
    return "".join(_LATEX_ESC.get(ch, ch) for ch in s)


# ---------------------------------------------------------------- derived tokens (generic)
RESP_EP = {"OCT": "oct2025", "FTX": "ftx", "SVB": "svb"}          # benchmark / multiplicity keys
RESP_EP_COV = {"OCT": "oct25", "FTX": "ftx", "SVB": "svb"}        # coverage_v2 keys
RESP_PLAYER = {"BIN": "Binance", "COI": "Coinbase", "BFX": "Bitfinex"}
RESP_ENT = {"MAK": "MakerSky", "COI": "Coinbase", "RET": "retail", "BIN": "Binance",
            "KRA": "Kraken", "BFX": "Bitfinex", "CRY": "Crypto.com"}
RESP_CV = {"D1D0": "D1_over_D0", "NFD1": "N_over_D1", "IFRAC": "I_over_D1_plus_I", "PD1": "P_over_D1"}
RESP_RET = {"EX": "exclude_vs_aggregate", "EXR": "exclude_remeasured_vs_aggregate",
            "SPL": "split_vs_aggregate", "RST": "aggregate_restricted_vs_exclude"}


def _ci_pair(v, eid):
    if v is None:
        raise KeyError(eid)          # interval not stored for this block: reported as missing
    return v


def resp_token(eid):
    """Derived tokens. Each resolves to a JSON value (class D), registered in the map."""
    # benchmark cells: gain (V), interval bounds (LO, HI), block count (N); cell diagnostics (SP, MS, MSLO, MSHI, R2, AR)
    m = re.fullmatch(r"BMC_(OCT|FTX|SVB)_(S\d+)_(6|12|24|48)_(V|LO|HI|N)", eid)
    if m:
        pref, sp, blk, f = m.groups()
        ep = RESP_EP[pref]
        inc = J(BM)["episodes"][ep]["cells"][sp]["incremental"]
        loc = f"episodes/{ep}/cells/{sp}/incremental (block {blk} h)"
        if f == "N":
            return reg_d(eid, BM, inc["n_blocks"][blk], "num", 0, loc + "/n_blocks", "number of blocks")
        if f == "V":
            return reg_d(eid, BM, inc["gain"], "pct", 1, f"episodes/{ep}/cells/{sp}/incremental/gain",
                         "gain = 1 - SSE/SSE_AR, 100 x")
        ci = _ci_pair(inc["ci95"][blk], eid)
        k = 0 if f == "LO" else 1
        return reg_d(eid, BM, ci[k], "pct", 1, loc + "/ci95", f"{'lower' if k == 0 else 'upper'} bound, 100 x")
    m = re.fullmatch(r"CIX_(OCT|FTX|SVB)_(S\d+)_(6|12|24|48)", eid)
    if m:
        pref, sp, blk = m.groups()
        v = resp_token(f"BMC_{pref}_{sp}_{blk}_V")
        lo = resp_token(f"BMC_{pref}_{sp}_{blk}_LO")
        hi = resp_token(f"BMC_{pref}_{sp}_{blk}_HI")
        return f"{v}\\% [{lo}\\%, {hi}\\%]"          # percent sign on every bound (gains are in percent)
    if eid == "N_SPECS_BM":
        return reg_d(eid, BM, len(J(BM)["episodes"]["oct2025"]["cells"]), "num", 0, "episodes/oct2025/cells", "number of specifications including S0")
    if eid == "N_CELLS_BM":
        n = sum(1 for ep in ("oct2025", "ftx", "svb") for sp, c in J(BM)["episodes"][ep]["cells"].items()
                if c.get("incremental") and sp != "S0")
        return reg_d(eid, BM, n, "num", 0, "episodes/*/cells/*/incremental (excluding S0)", "specification-episode cells with an increment")
    m = re.fullmatch(r"BMC_(OCT|FTX|SVB)_(S\d+)_(SP|MS|MSLO|MSHI|R2|AR)", eid)
    if m:
        pref, sp, f = m.groups()
        ep = RESP_EP[pref]
        cell = J(BM)["episodes"][ep]["cells"][sp]
        if f == "SP":
            return reg_d(eid, BM, _ci_pair(cell.get("spearman_vs_S2"), eid), "num", 3, f"episodes/{ep}/cells/{sp}/spearman_vs_S2", "Spearman on common entities")
        if f == "R2":
            return reg_d(eid, BM, cell["r2_os"], "num", 3, f"episodes/{ep}/cells/{sp}/r2_os", "pooled out-of-sample R2 vs mean")
        if f == "AR":
            return reg_d(eid, BM, cell["r2_os_base"], "num", 3, f"episodes/{ep}/cells/{sp}/r2_os_base", "out-of-sample R2 of the own-panel AR")
        ms = cell["ranking"]["max_share"]
        if f == "MS":
            return reg_d(eid, BM, ms["point"], "pct", 1, f"episodes/{ep}/cells/{sp}/ranking/max_share/point", "largest channel share, 100 x")
        k = 0 if f == "MSLO" else 1
        return reg_d(eid, BM, _ci_pair(ms["ci95_B200_24h"], eid)[k], "pct", 1, f"episodes/{ep}/cells/{sp}/ranking/max_share/ci95_B200_24h", "24-hour block interval, 100 x")
    # coverage_v2 headline ratios
    m = re.fullmatch(r"COVH_(OCT|FTX|SVB)_(D1D0|NFD1|IFRAC|PD1)", eid)
    if m:
        pref, key = m.groups()
        ep = RESP_EP_COV[pref]
        return reg_d(eid, COVV2, J(COVV2)["headline"][ep][RESP_CV[key]], "pct", 1,
                     f"headline/{ep}/{RESP_CV[key]}", "ratio, 100 x")
    # multiplicity family F1 (network increment over AR, 24-hour blocks)
    m = re.fullmatch(r"MF1_(OCT|FTX|SVB)_(V|LO|HI|P|HOLM)", eid)
    if m:
        pref, f = m.groups()
        ep = RESP_EP[pref]
        F1 = J(MULT)["F1_network_over_ar"]
        e = F1["episodes"][ep]
        if f == "V":
            return reg_d(eid, MULT, e["gain"], "pct", 1, f"F1_network_over_ar/episodes/{ep}/gain", "gain, 100 x")
        if f in ("LO", "HI"):
            return reg_d(eid, MULT, e["ci95_24h"][0 if f == "LO" else 1], "pct", 1, f"F1_network_over_ar/episodes/{ep}/ci95_24h", "24-hour bound, 100 x")
        if f == "P":
            return reg_d(eid, MULT, e["p_two_sided"], "num", 3, f"F1_network_over_ar/episodes/{ep}/p_two_sided", "two-sided bootstrap p")
        return reg_d(eid, MULT, F1["holm_p"][ep], "num", 3, f"F1_network_over_ar/holm_p/{ep}", "Holm p within F1")
    # multiplicity family F2 (graph diagnostics)
    m = re.fullmatch(r"MF2_(OCT|FTX|SVB)_(REV|SYM)_(V|LO|HI|P|HOLM)", eid)
    if m:
        pref, c, f = m.groups()
        ep = RESP_EP[pref]
        contrast = "reversed_minus_true" if c == "REV" else "symmetric_minus_true"
        F2 = J(MULT)["F2_falsification"]
        e = F2["episodes"][ep][contrast]
        loc = f"F2_falsification/episodes/{ep}/{contrast}"
        if f == "V":
            return reg_d(eid, MULT, e["mean_diff"], "num", 4, loc + "/mean_diff", "alternative minus true, squared error")
        if f in ("LO", "HI"):
            return reg_d(eid, MULT, e["ci95"][0 if f == "LO" else 1], "num", 4, loc + "/ci95", "bound")
        raw = F2["p_raw"][f"{ep}:{contrast}"] if f == "P" else F2["holm_p"][f"{ep}:{contrast}"]
        if float(raw) == 0.0:
            return reg_manual(eid, "D", "0", 0, MULT, loc, "bootstrap p at its floor", tex="$<0.0005$")
        return reg_d(eid, MULT, raw, "num", 3, ("F2_falsification/p_raw/" if f == "P" else "F2_falsification/holm_p/") + f"{ep}:{contrast}", "p-value")
    # retail variants: Spearman against the aggregate on common named entities, top-3 overlap, max share
    m = re.fullmatch(r"RETC_(OCT|FTX|SVB)_(EX|EXR|SPL|RST)_(SP|SPLO|SPHI|OV|MS|MSLO|MSHI)", eid)
    if m:
        pref, var, f = m.groups()
        ep = RESP_EP[pref]
        c = J(RET)["episodes"][ep]["comparisons"][RESP_RET[var]]
        loc = f"episodes/{ep}/comparisons/{RESP_RET[var]}"
        if f == "SP":
            return reg_d(eid, RET, c["spearman_point"], "num", 3, loc + "/spearman_point", "Spearman, common named entities")
        if f in ("SPLO", "SPHI"):
            return reg_d(eid, RET, _ci_pair(c["spearman_boot_ci95"], eid)[0 if f == "SPLO" else 1], "num", 3, loc + "/spearman_boot_ci95", "bootstrap bound")
        if f == "OV":
            ov = c["top3_point"]["overlap"] if "top3_point" in c else c["top3_overlap"]
            return reg_d(eid, RET, ov, "num", 0, loc, "top-3 overlap count")
        ms = c["max_share"]
        if f == "MS":
            return reg_d(eid, RET, ms["variant"], "pct", 1, loc + "/max_share/variant", "largest share, variant, 100 x")
        return reg_d(eid, RET, ms["variant_ci95"][0 if f == "MSLO" else 1], "pct", 1, loc + "/max_share/variant_ci95", "bootstrap bound, 100 x")
    m = re.fullmatch(r"RETM_(AGG|EXC)", eid)
    if m:
        var = "aggregate" if m.group(1) == "AGG" else "exclude"
        return reg_d(eid, RET, J(RET)["episodes"]["oct2025"]["variants"][var]["exported_risk_point"]["MakerSky"], "num", 1,
                     f"episodes/oct2025/variants/{var}/exported_risk_point/MakerSky", "exported risk, z-score-hours")
    # Shapley games for Bybit (uncertainty.json attribution.shapley_bybit)
    m = re.fullmatch(r"SHP_(CH|CB|PR|PL|SRC|INT)_(BIN|COI|BFX)_(V|LO|HI)", eid)
    if m:
        g, pl_, f = m.groups()
        sb = J(UNC)["attribution"]["shapley_bybit"]
        player = RESP_PLAYER[pl_]
        block, pkey, ckey = {"CH": ("clamp_hinge", "point", "ci95"),
                             "CB": ("clamp_linear_beta", "point", "ci95"),
                             "PR": ("propagate", "point", "ci95"),
                             "PL": ("propagate", "linear_point", "linear_ci95"),
                             "SRC": ("propagate", "source_credit_point", "source_credit_ci95"),
                             "INT": ("propagate", "intermediary_credit_point", "intermediary_credit_ci95")}[g]
        if f == "V":
            return reg_d(eid, UNC, sb[block][pkey][player], "num", 2, f"shapley_bybit/{block}/{pkey}/{player}", "point, z-score-hours")
        return reg_d(eid, UNC, sb[block][ckey][player][0 if f == "LO" else 1], "num", 2, f"shapley_bybit/{block}/{ckey}/{player}", "24-hour interval bound")
    m = re.fullmatch(r"SHT_PR_(V|LO|HI)", eid)
    if m:
        pr = J(UNC)["attribution"]["shapley_bybit"]["propagate"]
        if m.group(1) == "V":
            return reg_d(eid, UNC, pr["total_point"], "num", 2, "shapley_bybit/propagate/total_point", "sum of three players")
        return reg_d(eid, UNC, pr["total_ci95"][0 if m.group(1) == "LO" else 1], "num", 2, "shapley_bybit/propagate/total_ci95", "interval bound")
    m = re.fullmatch(r"SHA9_(BIN|CRY|KRA|TOT)_(V|LO|HI)", eid)
    if m:
        pa = J(UNC)["attribution"]["shapley_bybit"]["propagate_all_parents"]
        key = m.group(1)
        k = {"V": None, "LO": 0, "HI": 1}[m.group(2)]
        if key == "TOT":
            val = pa["total_point"] if k is None else pa["total_ci95"][k]
            loc = "propagate_all_parents/total_" + ("point" if k is None else "ci95")
        else:
            name = {"BIN": "Binance", "CRY": "Crypto.com", "KRA": "Kraken"}[key]
            val = pa["point"][name] if k is None else pa["ci95"][name][k]
            loc = f"propagate_all_parents/{'point' if k is None else 'ci95'}/{name}"
        return reg_d(eid, UNC, val, "num", 2, loc, "nine-parent propagation game, z-score-hours")
    # ranking probabilities and intervals (uncertainty.json ranking.by_entity)
    m = re.fullmatch(r"RANKP_(MAK|COI|RET|BIN|KRA|BFX|CRY)_(T1|T3)", eid)
    if m:
        name = RESP_ENT[m.group(1)]
        key = "p_top1" if m.group(2) == "T1" else "p_top3"
        return reg_d(eid, UNC, J(UNC)["ranking"]["by_entity"][name][key], "num", 2, f"ranking/by_entity/{name}/{key}", "probability (B=300)")
    m = re.fullmatch(r"RANKCI_(MAK|COI|RET|BIN|KRA|BFX|CRY)_(LO|HI)", eid)
    if m:
        name = RESP_ENT[m.group(1)]
        return reg_d(eid, UNC, J(UNC)["ranking"]["by_entity"][name]["rank_ci95"][0 if m.group(2) == "LO" else 1],
                     "num", 0, f"ranking/by_entity/{name}/rank_ci95", "rank interval bound")
    # block-length grid for the coefficient-bootstrap max share
    m = re.fullmatch(r"BLKMS_(6|12|24|48)_(LO|HI)", eid)
    if m:
        b = m.group(1)
        return reg_d(eid, BLK, J(BLK)["coefficient_bootstrap"][b]["max_share_ci95"][0 if m.group(2) == "LO" else 1],
                     "pct", 1, f"coefficient_bootstrap/{b}/max_share_ci95", "100 x")
    # latent-shock sensitivity (revision3.json)
    m = re.fullmatch(r"LSS_(MOD|STR)_(SP|OV)", eid)
    if m:
        lat = J(REV3)["latent_shock"]["moderate" if m.group(1) == "MOD" else "strong"]
        if m.group(2) == "SP":
            return reg_d(eid, REV3, lat["ranking_spearman_vs_base"], "num", 2, "latent_shock/ranking_spearman_vs_base", "Spearman vs base")
        return reg_d(eid, REV3, round(3 * lat["top3_overlap"]), "num", 0, "latent_shock/top3_overlap", "overlap count (fraction x 3)")
    # counts of multiplier tightness classes (analytics.json hourly)
    m = re.fullmatch(r"PRC_(MULT|BOUND|INT|ZERO)", eid)
    if m:
        key = {"MULT": "at_multiplier", "BOUND": "at_bound", "INT": "interior", "ZERO": "zero_interval"}[m.group(1)]
        return reg_d(eid, ANA, J(ANA)["hourly"]["prop2c_tightness"]["counts"][key], "num", 0,
                     f"hourly/prop2c_tightness/counts/{key}", "count of ordered pairs")
    # composite "value [lo, hi]" for the Shapley games and the nine-parent game
    m = re.fullmatch(r"SHX_(CH|CB|PR|PL|SRC|INT)_(BIN|COI|BFX)", eid)
    if m:
        g, pl_ = m.groups()
        return "{} [{}, {}]".format(*[resp_token(f"SHP_{g}_{pl_}_{f}") for f in ("V", "LO", "HI")])
    m = re.fullmatch(r"SHX9_(BIN|CRY|KRA|TOT)", eid)
    if m:
        return "{} [{}, {}]".format(*[resp_token(f"SHA9_{m.group(1)}_{f}") for f in ("V", "LO", "HI")])
    m = re.fullmatch(r"SHXT_PR", eid)
    if m:
        return "{} [{}, {}]".format(*[resp_token(f"SHT_PR_{f}") for f in ("V", "LO", "HI")])
    m = re.fullmatch(r"ESB_(MEAN|LO|HI)", eid)
    if m:
        es = J(UNC)["ranking"]["expected_shortfall"]["spearman_es_vs_var_bootstrap"]
        if m.group(1) == "MEAN":
            return reg_d(eid, UNC, es["mean"], "num", 3, "ranking/expected_shortfall/spearman_es_vs_var_bootstrap/mean", "bootstrap mean Spearman, ES vs VaR")
        return reg_d(eid, UNC, es["ci95"][0 if m.group(1) == "LO" else 1], "num", 3,
                     "ranking/expected_shortfall/spearman_es_vs_var_bootstrap/ci95", "bootstrap bound")
    m = re.fullmatch(r"BLKP_(6|12|24|48)_(MAK|COI|RET)", eid)
    if m:
        name = RESP_ENT[m.group(2)]
        return reg_d(eid, BLK, J(BLK)["coefficient_bootstrap"][m.group(1)]["p_top3_top3"][name], "num", 2,
                     f"coefficient_bootstrap/{m.group(1)}/p_top3_top3/{name}", "probability of top-3 (B=200)")
    if eid == "NBLK_FIT":
        n = J(FIN)["n_fit_hours"] // J(FIN)["settings"]["block_len"]
        return reg_d(eid, FIN, n, "num", 0, "n_fit_hours / settings/block_len", "fit-window blocks of 24 hours")
    raise KeyError(eid)



STRINGS = {"ENTITY_LIST": lambda: entity_list_text()}

DERIVED_IDS = {"R2_MIN", "R2_MIN_ENT", "AAVE_SSE_SHARE", "OOS_OTHER_MIN", "OOS_OTHER_MAX",
               "PW_MIN_3TO6", "PW_MAX_3TO6", "RV_MIN", "RV_MAX", "RECVOL_MAX", "COV_MIN", "COV_MAX",
               "USDE_MAXREL", "H3_N", "TS_FLOOR", "PL_START", "RIDGE_ALPHA", "PL_STEP", "PL_GAP", "TS_MIN",
               "PL_THRESH", "TS_THRESH", "ROLL", "MINP", "W_NET", "W_TOT", "RMSE_EPS", "SD_PERT",
               "PREC_ACCEPT", "OVL_MIN", "SHA_ETHLABELS", "SHA_ETHERSCAN", "SHA_SPELLBOOK",
               "SH_BIN_LO", "SH_BIN_HI", "SH_COI_LO", "SH_COI_HI", "SH_BFX_LO", "SH_BFX_HI", "PW_RETAIL_MAKER"}


def token_value(eid):
    if eid in TABLES or eid in STRINGS:
        raise KeyError(eid)
    if eid in DERIVED_IDS:
        return derived(eid)
    if eid in VALUES:
        return VALUES[eid][1]
    if spec_by_id(eid) is not None:
        return render_spec(eid)
    # per-extract Tier-0 tokens
    m = re.fullmatch(r"(OVL|PREC|RECVOL|RECCNT|DET|HOLDOUT)_(oct25_hourly|ftx_hourly|svb_hourly|core_daily)", eid)
    if m:
        kind, x = m.groups()
        chosen = J(DBD)["sweeps"]["validation"][x]["chosen"]
        field = {"OVL": ("overlap", "num", 0), "PREC": ("precision", "num", 2),
                 "RECVOL": ("recall_volume", "pct", 1), "RECCNT": ("recall_count", "pct", 1),
                 "DET": ("detections", "num", 0), "HOLDOUT": (None, "num", 0)}[kind]
        if field[0] is None:
            return reg_path(eid, DBD, ["sweeps", "validation", x, "holdout_addresses"], "num", 0)
        return reg_path(eid, DBD, ["sweeps", "validation", x, chosen, field[0]], field[1], field[2])
    return extra_token(eid)


# ---------------------------------------------------------------- templating
TOK = re.compile(r"@@([A-Za-z0-9_]+)@@")


def render_text(template):
    missing = []

    def sub(m):
        eid = m.group(1)
        if eid in TABLES:
            return TABLES[eid]()
        if eid in STRINGS:
            return STRINGS[eid]()
        try:
            return token_value(eid)
        except KeyError as ex:
            missing.append(eid)
            return f"<<MISSING {eid}>>"

    out = TOK.sub(sub, template)
    if missing:
        raise SystemExit(f"unresolved tokens: {sorted(set(missing))}")
    return out


def anchors_for(template):
    """Tex anchor: up to 8 words around the first occurrence of each token, with printed value."""
    plain_src = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", template)
    plain_src = plain_src.replace("$", " ").replace("{", " ").replace("}", " ").replace("~", " ")
    res = {}
    words = re.split(r"\s+", plain_src)
    joined = []
    for w in words:
        joined.append(w)
    for idx, w in enumerate(words):
        for m in TOK.finditer(w):
            eid = m.group(1)
            if eid in res or eid in TABLES or eid in STRINGS:
                continue
            lo = max(0, idx - 4)
            hi = min(len(words), idx + 4)
            span = " ".join(words[lo:hi])
            span = re.sub(r"@@([A-Za-z0-9_]+)@@", lambda mm: VALUES.get(mm.group(1), ("?", "?"))[0]
                          if mm.group(1) in VALUES else mm.group(0), span)
            res[eid] = span.strip()
    return res


def fill_anchor_entries(template_for_anchor):
    anc = anchors_for(template_for_anchor)
    for ent in ENTRIES:
        if ent["id"] in anc:
            ent["tex_anchor"] = anc[ent["id"]]
    for man in MANUAL:
        if man["id"] in anc:
            man["tex_anchor"] = anc[man["id"]]
        else:
            man["tex_anchor"] = man["id"].replace("_", " ").lower()


TABLE_PREFIX = [("T2POOL", "tab:explained pooled"), ("T2", "tab:explained"), ("ABD", "tab:abduction"),
                ("CH", "tab:channels"), ("RK", "tab:rank"), ("DG", "tab:diagnostics"), ("EV", "tab:events"),
                ("T0", "tab:tier0"), ("BD", "tab:bounds"), ("SAMP", "tab:samples")]


def table_anchor(ent):
    """Anchor for a table cell: table label plus the selector values and last key of its path."""
    eid = ent["id"]
    for pre, label in TABLE_PREFIX:
        if re.fullmatch(pre + r"[A-Z0-9]*_\d{4}", eid):
            words = [label]
            for p in ent["path"]:
                if isinstance(p, dict):
                    words += [str(v) for v in p.values()]
                elif isinstance(p, str) and p not in ("events",):
                    words.append(p)
            words = [w for w in words if w not in ("ci95",)]
            return " ".join(words[:8])
    if re.fullmatch(r"T1_[A-Z]+|T2_HOM", eid):
        return "tab:resval " + eid
    return eid.replace("_", " ").lower()


def main():
    tpl_path = SCR / "ms_template.tex"
    template = tpl_path.read_text()
    # resolve everything first (fills registries)
    out = render_text(template)
    # table-cell anchors are row/column descriptors
    fill_anchor_entries(template)
    for ent in ENTRIES:
        if not ent["tex_anchor"]:
            ent["tex_anchor"] = table_anchor(ent)
    manuscript = REPO / "manuscript" / "vein_manuscript.tex"
    manuscript.write_text(out)
    print(f"wrote {manuscript}")


if __name__ == "__main__":
    main()
