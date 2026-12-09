#!/usr/bin/env python3
"""Build results/data_snapshot/: the raw BigQuery and market inputs the analysis reads.

  python run_snapshot.py                 build every file (BigQuery reads are cached in data_cache/)
  python run_snapshot.py --check-equality   build contexts from BigQuery and from the snapshot
                                            and assert the frames are equal (writes equality_check.json)
  python run_snapshot.py --retail-dry-run   dry-run the three retail-split queries (no billing) and
                                            check the total against RETAIL_BUDGET_GIB
  python run_snapshot.py --retail           run them once and add the rows to the existing manifest
  python run_snapshot.py --edges            run the labelled-edge request of the resolver validation
                                            and add it to the existing manifest (other files kept)

Flow rows come from bq_flows.load_flow_rows_raw, which runs the same flow_sql text as the
analysis (before USD conversion, the minimum-volume threshold and top-k). Price files come from
the market_data loaders over exactly the windows the analysis requests (no margin: the API's
points depend on the request, see vein/snapshot.py).
Set VEIN_SNAPSHOT_DIR to write somewhere other than results/data_snapshot/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from vein import bq, bq_flows, bq_sql, config, market_data as md, snapshot as snap

FLOW_COLS = ["req", "day", "token", "from_entity", "to_entity", "from_src", "to_src",
             "volume", "n_tx"]
SIZE_LIMIT_MB = 50


def _gzip_csv(df: pd.DataFrame, path: Path) -> int:
    """Deterministic gzip (mtime 0), so the sha256 in the manifest depends on the content only.
    Floats are written in shortest round-trip form and read back with float_precision="round_trip"
    (vein.snapshot), so the frames are bit-identical to the BigQuery values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    return len(df)


def build_flows(out: Path, files: dict) -> dict:
    """Raw rows of every query in snapshot.FLOW_REQUESTS (the queries the analysis issues, same
    SQL text, so BigQuery results come from data_cache/ when present). Returns the label
    fingerprint of each epoch, which must be the same for every query in that epoch."""
    fingerprints: dict = {}
    by_extract: dict = {}
    for key, bucket, tokens, start, end in snap.FLOW_REQUESTS:
        meta: dict = {}
        df = bq_flows.load_flow_rows_raw(start, end, tokens, bucket, meta=meta)
        if bq_sql.select_extract(start, end, tokens, bucket) != key:
            raise RuntimeError(f"{key}: select_extract does not resolve to this extract")
        df.insert(0, "req", snap.request_key(bucket, tokens, start, end))
        by_extract.setdefault(key, []).append((df, meta))
        fingerprints.setdefault(config.BQ_EXTRACTS[key]["epoch"], set()).add(meta["label_fingerprint"])
        print(f"  flows {key} {snap.request_key(bucket, tokens, start, end)}: {len(df)} rows, "
              f"sql {meta['sql_hash']}", flush=True)
    for key, items in by_extract.items():
        spec = config.BQ_EXTRACTS[key]
        out_df = pd.concat([d for d, _ in items], ignore_index=True)[FLOW_COLS]
        name = snap.FLOW_FILES[key]
        rows = _gzip_csv(out_df, out / name)
        files[name] = snap.file_entry(
            out / name, rows=rows, kind="flows_raw", extract=key,
            window=[str(spec["start"]), str(spec["end"])],
            requests=[d["req"].iloc[0] for d, _ in items],
            epoch=spec["epoch"], label_fingerprint=items[-1][1]["label_fingerprint"],
            sql_hashes=[m["sql_hash"] for _, m in items])
    bad = {e: f for e, f in fingerprints.items() if len(f) != 1}
    if bad:
        raise RuntimeError(f"label fingerprints differ within an epoch: {bad}")
    return {e: f.pop() for e, f in fingerprints.items()}


def build_edges(out: Path, files: dict) -> None:
    """Rows of every labelled-edge request (snap.EDGE_REQUESTS), the edges_sql query the resolver
    validation runs. Served from data_cache/ when present; otherwise billed through bq.run_sql
    (dry run and per-query cap apply)."""
    parts, sql_hashes, fps, windows = [], [], set(), []
    for key, token, start, end in snap.EDGE_REQUESTS:
        meta: dict = {}
        rows = bq_flows.edges_request(token, start, end, meta=meta)
        if meta["extract"] != key:
            raise RuntimeError(f"{token} {start}..{end}: select_extract gives {meta['extract']}, "
                               f"expected {key}")
        req = snap.edge_request_key(token, start, end)
        part = pd.DataFrame(rows, columns=snap.EDGE_COLS)
        part.insert(0, "req", req)
        parts.append((part, req, meta))
        sql_hashes.append(meta["sql_hash"])
        windows.append([token, str(start), str(end)])
        fps.add(meta["label_fingerprint"])
        print(f"  edges {req}: {len(part)} rows, sql {meta['sql_hash']}", flush=True)
    if len(fps) != 1:
        raise RuntimeError(f"label fingerprints differ between edge requests: {fps}")
    out_df = pd.concat([p for p, _, _ in parts], ignore_index=True)[["req"] + snap.EDGE_COLS]
    n = _gzip_csv(out_df, out / snap.EDGE_FILE)
    billed = 0
    for sql_hash in sql_hashes:
        billed += int(json.loads(bq._cache_path(sql_hash).read_text()).get("billed_bytes", 0))
    files[snap.EDGE_FILE] = snap.file_entry(
        out / snap.EDGE_FILE, rows=n, kind="labelled_edges",
        requests=[req for _, req, _ in parts], extracts=[m["extract"] for _, _, m in parts],
        windows=windows, label_fingerprint=fps.pop(), sql_hashes=sql_hashes, billed_bytes=billed)
    print(f"  labelled edges: {n} rows, billed {billed / bq.GIB:.3f} GiB", flush=True)


def build_lido(out: Path, files: dict) -> None:
    spec = config.BQ_EXTRACTS["oct25_lido"]
    rows = bq_flows.lido_rows_bq(spec["start"], spec["end"], "oct25_lido")
    df = pd.DataFrame(rows, columns=["hour", "steth_mint", "steth_wq_in", "steth_gross", "n_tx"])
    n = _gzip_csv(df, out / snap.LIDO_FILE)
    files[snap.LIDO_FILE] = snap.file_entry(out / snap.LIDO_FILE, rows=n, kind="lido_raw",
                                            extract="oct25_lido",
                                            window=[str(spec["start"]), str(spec["end"])])
    print(f"  lido: {n} hourly rows", flush=True)


def build_eth(out: Path, files: dict) -> None:
    parts = []
    for s, e in snap.ETH_REQUESTS:
        x = md.coingecko_prices("ethereum", s, e)
        parts.append(pd.DataFrame({"req_start": str(s), "req_end": str(e),
                                   "ts": pd.DatetimeIndex(x.index).strftime("%Y-%m-%d"),
                                   "price": x.to_numpy()}))
    df = pd.concat(parts, ignore_index=True)
    n = _gzip_csv(df, out / snap.ETH_FILE)
    files[snap.ETH_FILE] = snap.file_entry(out / snap.ETH_FILE, rows=n, kind="eth_daily",
                                           requests=[[str(s), str(e)] for s, e in snap.ETH_REQUESTS])
    print(f"  eth daily: {n} rows over {len(snap.ETH_REQUESTS)} requests", flush=True)


def _long(series_by_asset: dict, assets: dict) -> pd.DataFrame:
    parts = []
    for ticker, s in series_by_asset.items():
        parts.append(pd.DataFrame({"asset": ticker, "coingecko_id": assets[ticker],
                                   "ts": pd.DatetimeIndex(s.index).strftime("%Y-%m-%dT%H:%M:%S"),
                                   "price": s.to_numpy()}))
    cols = ["asset", "coingecko_id", "ts", "price"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def build_prices(out: Path, files: dict) -> None:
    for ep, (s, e) in snap.EPISODES.items():
        for kind, fetch in (("hourly", md.hourly_prices), ("daily", md.coingecko_prices)):
            series, empty = {}, []
            for ticker, cg in config.MARKET_ASSETS.items():
                x = fetch(cg, s, e)
                if x is None or x.empty:
                    empty.append(ticker)
                    continue
                series[ticker] = x
            df = _long(series, config.MARKET_ASSETS)
            name = f"prices_{kind}_{ep}.csv.gz"
            n = _gzip_csv(df, out / name)
            files[name] = snap.file_entry(out / name, rows=n, kind=f"prices_{kind}", episode=ep,
                                          window=[str(s), str(e)],
                                          assets_without_quotes=empty)
            print(f"  prices {kind} {ep}: {n} rows, no quotes for {empty or 'none'}", flush=True)


RETAIL_BUDGET_GIB = 12.0     # total billed for the three retail-split queries (revision R1)
RETAIL_COLS = ["req"] + [c for c in FLOW_COLS if c != "req"]


def retail_queries() -> dict:
    """episode -> (sql, label fingerprint, meta) for the retail-split requests. Resolves the
    extract and label tables (no query is billed here)."""
    out = {}
    for ep, (key, bucket, tokens, start, end, fit_end) in snap.RETAIL_REQUESTS.items():
        meta: dict = {}
        sql, ekey, fp, usd = bq_flows.retail_split_query(start, end, tokens, bucket, fit_end)
        if ekey != key:
            raise RuntimeError(f"{ep}: select_extract gives {ekey}, expected {key}")
        meta.update(extract=ekey, label_fingerprint=fp, sql_hash=bq.sql_hash(sql),
                    usd_per_unit=usd, fit_end=str(fit_end), window=[str(start), str(end)])
        out[ep] = (sql, fp, meta)
    return out


def retail_dry_run() -> dict:
    """Dry-run every retail-split query and check the total against RETAIL_BUDGET_GIB."""
    est = {}
    for ep, (sql, _fp, meta) in retail_queries().items():
        b = bq.dry_run_bytes(sql)
        est[ep] = {"est_bytes": b, "est_gib": b / bq.GIB, "sql_hash": meta["sql_hash"]}
        print(f"  retail {ep}: dry run {b / bq.GIB:.3f} GiB (sql {meta['sql_hash']})", flush=True)
    total = sum(v["est_gib"] for v in est.values())
    print(f"  retail total dry run {total:.3f} GiB (budget {RETAIL_BUDGET_GIB:.1f} GiB)", flush=True)
    if total > RETAIL_BUDGET_GIB:
        raise RuntimeError(f"retail-split dry run {total:.2f} GiB exceeds the budget "
                           f"{RETAIL_BUDGET_GIB:.1f} GiB; nothing billed")
    return {"total_gib": total, "per_episode": est}


def build_retail(out: Path, files: dict, fingerprints: dict) -> dict:
    """Run each retail-split query once (billed; cached in data_cache/ afterwards) and store its
    rows. Checks the label fingerprint against the snapshot's own label table for the epoch."""
    dry = retail_dry_run()
    for ep, (sql, fp, meta) in retail_queries().items():
        key, bucket, tokens, start, end, fit_end = snap.RETAIL_REQUESTS[ep]
        epoch = config.BQ_EXTRACTS[key]["epoch"]
        if fingerprints.get(epoch) != fp:
            raise RuntimeError(f"{ep}: label fingerprint {fp} differs from the snapshot's "
                               f"{fingerprints.get(epoch)} for epoch {epoch}")
        rows = bq.run_sql(sql, name=f"vein_retail_split_{ep}")
        df = pd.DataFrame(rows, columns=RAW_COLS_RETAIL)
        req = snap.retail_request_key(bucket, tokens, start, end, fit_end)
        df.insert(0, "req", req)
        name = snap.RETAIL_FILES[ep]
        n = _gzip_csv(df[RETAIL_COLS], out / name)
        cache = json.loads((bq._cache_path(bq.sql_hash(sql))).read_text())
        files[name] = snap.file_entry(
            out / name, rows=n, kind="retail_split", episode=ep, extract=key,
            window=[str(start), str(end)], fit_end=str(fit_end), requests=[req],
            label_fingerprint=fp, sql_hash=meta["sql_hash"], usd_per_unit=meta["usd_per_unit"],
            size_threshold=bq_flows.RETAIL_SIZE_THRESHOLD,
            billed_bytes=int(cache.get("billed_bytes", 0)), dry_run_gib=dry["per_episode"][ep]["est_gib"])
        print(f"  retail {ep}: {n} rows, billed {cache.get('billed_bytes', 0) / bq.GIB:.3f} GiB",
              flush=True)
    return {"billed_gib": sum(files[snap.RETAIL_FILES[e]]["billed_bytes"] for e in snap.RETAIL_FILES) / bq.GIB,
            "dry_run_gib": dry["total_gib"]}


RAW_COLS_RETAIL = bq_flows.RAW_FLOW_COLS


def write_manifest(out: Path, files: dict, fingerprints: dict) -> dict:
    total_bytes = sum(v["bytes"] for v in files.values())
    total_rows = sum(v.get("rows", 0) for v in files.values())
    man = {"generated": dt.date.today().isoformat(),
           "label_fingerprints": fingerprints,
           "bq_source": config.BQ_SOURCE,
           "bq_project": os.environ.get("GCP_PROJECT_ID"),
           "bq_dataset": config.BQ_DATASET,
           "extracts": {k: {"window": [str(v["start"]), str(v["end"])], "tokens": v["tokens"],
                            "bucket": v["bucket"], "epoch": v["epoch"]}
                        for k, v in config.BQ_EXTRACTS.items()},
           "episodes": snap.episode_windows(),
           "price_margin_days": 0,
           "total_bytes": total_bytes, "total_rows": total_rows,
           "size_limit_mb": SIZE_LIMIT_MB, "commit_ready": total_bytes < SIZE_LIMIT_MB * 2 ** 20,
           "files": files}
    (out / snap.MANIFEST).write_text(json.dumps(man, indent=2, default=str) + "\n")
    return man


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files: dict = {}
    print("[snapshot] flows (BigQuery, cached where possible)", flush=True)
    fps = build_flows(out, files)
    print("[snapshot] labelled edges (resolver validation)", flush=True)
    build_edges(out, files)
    print("[snapshot] lido", flush=True)
    build_lido(out, files)
    print("[snapshot] eth", flush=True)
    build_eth(out, files)
    print("[snapshot] market prices (DefiLlama)", flush=True)
    build_prices(out, files)
    man = write_manifest(out, files, fps)
    snap.reset_caches()
    print(f"[snapshot] {len(files)} files, {man['total_rows']} rows, "
          f"{man['total_bytes'] / 2 ** 20:.2f} MiB (commit-ready: {man['commit_ready']})")
    for name, v in files.items():
        print(f"  {name:32s} {v.get('rows', 0):>9} rows {v['bytes'] / 2 ** 20:8.3f} MiB")
    return man


# ---------------------------------------------------------------------------
# equality of the two paths
# ---------------------------------------------------------------------------
EVENT_WINDOWS = {"FTX": (dt.date(2022, 10, 1), dt.date(2022, 11, 16)),
                 "SVB": (dt.date(2023, 2, 1), dt.date(2023, 3, 16))}
EVENT_TOKENS = ["USDC", "USDT", "WETH"]


def _run_cases(enabled: bool) -> dict:
    """The contexts the analysis builds, with VEIN_SNAPSHOT set to `enabled`."""
    from vein import pipeline as pl

    os.environ["VEIN_SNAPSHOT"] = "1" if enabled else "0"
    snap.reset_caches()
    res = {"hourly_context": pl.build_hourly_context(k=12)}
    for ev, (s, e) in EVENT_WINDOWS.items():
        for bucket, min_vol in (("hour", 1e3), ("day", 1e6)):
            flows, prices = pl.load_window_inputs(s, e, EVENT_TOKENS, bucket=bucket,
                                                  min_addr_volume=min_vol, k=12)
            res[f"window_{ev}_{bucket}"] = {"flows": flows, "prices": prices}
    res["lido"] = bq_flows.lido_series_bq(dt.date(2025, 9, 15), dt.date(2025, 10, 25))
    res["core_flows_daily"] = bq_flows.load_resolved_flows_bq(
        dt.date(2025, 1, 1), dt.date(2026, 6, 30), config.BQ_EXTRACTS["core_daily"]["tokens"],
        None, "day", 5e6)
    res["oct_flows_daily"] = bq_flows.load_resolved_flows_bq(
        dt.date(2025, 10, 1), dt.date(2025, 10, 22), EVENT_TOKENS, None, "day", 5e6)
    return res


def _compare(name: str, a, b, results: dict) -> bool:
    """Record whether a and b are equal (exact). Recurses into dicts of frames."""
    if isinstance(a, dict) and isinstance(b, dict):
        return all([_compare(f"{name}.{k}", a[k], b[k], results) for k in a])
    try:
        if isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        elif isinstance(a, pd.Series):
            pd.testing.assert_series_equal(a, b, check_exact=True)
        else:
            assert a == b, f"{a!r} != {b!r}"
        results[name] = "equal"
        return True
    except Exception as ex:  # noqa: BLE001 - recorded, not raised
        results[name] = f"DIFFERENT: {str(ex)[:300]}"
        return False


def check_equality(out: Path) -> dict:
    """BigQuery path (cached rows) against the snapshot path, on the real data."""
    prev = os.environ.get("VEIN_SNAPSHOT")
    try:
        bq_side = _run_cases(False)
        snap_side = _run_cases(True)
    finally:
        if prev is None:
            os.environ.pop("VEIN_SNAPSHOT", None)
        else:
            os.environ["VEIN_SNAPSHOT"] = prev
        snap.reset_caches()
    results: dict = {}
    ok = True
    for key in bq_side:
        if key == "hourly_context":
            a, b = bq_side[key], snap_side[key]
            for attr in ["flows", "prices", "prices_ffill", "lido", "stress", "stress_meta",
                         "etypes", "entities", "graph"]:
                ok &= _compare(f"hourly_context.{attr}", getattr(a, attr), getattr(b, attr), results)
        else:
            ok &= _compare(key, bq_side[key], snap_side[key], results)
    out_json = {"generated": dt.date.today().isoformat(), "equal": bool(ok), "checks": results,
                "note": "BigQuery path (rows cached in data_cache) against VEIN_SNAPSHOT=1"}
    (out / "equality_check.json").write_text(json.dumps(out_json, indent=2) + "\n")
    n_ok = sum(v == "equal" for v in results.values())
    print(f"[equality] {'PASS' if ok else 'FAIL'}: {n_ok}/{len(results)} checks equal")
    for k, v in results.items():
        if v != "equal":
            print(f"  {k}: {v}")
    return out_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-equality", action="store_true",
                    help="assert BigQuery and snapshot paths give equal frames (no new billing "
                         "once the flow queries are cached)")
    ap.add_argument("--equality-only", action="store_true", help="skip the build, run the check")
    ap.add_argument("--retail-dry-run", action="store_true",
                    help="dry-run the retail-split queries (no billing) and check the budget")
    ap.add_argument("--retail", action="store_true",
                    help="run the retail-split queries once and add them to the existing manifest "
                         "(other snapshot files are kept)")
    ap.add_argument("--edges", action="store_true",
                    help="run the labelled-edge request of the resolver validation and add it to "
                         "the existing manifest (other snapshot files are kept)")
    args = ap.parse_args(argv)
    out = snap.snapshot_dir()
    if args.retail_dry_run:
        retail_dry_run()
        return 0
    if args.edges:
        man = snap.manifest() if (out / snap.MANIFEST).exists() else None
        if man is None:
            raise SystemExit("run run_snapshot.py first: the manifest holds the label fingerprints")
        files = dict(man["files"])
        build_edges(out, files)
        write_manifest(out, files, man["label_fingerprints"])
        snap.reset_caches()
        print(f"[snapshot] manifest updated: {len(files)} files")
        return 0
    if args.retail:
        man = snap.manifest() if (out / snap.MANIFEST).exists() else None
        if man is None:
            raise SystemExit("run run_snapshot.py first: the manifest holds the label fingerprints")
        files = dict(man["files"])
        build_retail(out, files, man["label_fingerprints"])
        write_manifest(out, files, man["label_fingerprints"])
        snap.reset_caches()
        print(f"[snapshot] manifest updated: {len(files)} files")
        return 0
    if not args.equality_only:
        build(out)
    if args.check_equality or args.equality_only:
        res = check_equality(out)
        return 0 if res["equal"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
