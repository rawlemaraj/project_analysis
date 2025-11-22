from __future__ import annotations

import os
from typing import List, Tuple


def detect_platform_from_path(path: str) -> str:
    name = path.lower()
    if "netscout" in name:
        return "netscout"
    if "thousand" in name or "thousandeyes" in name:
        return "thousandeyes"
    if "corvil" in name or "corvile" in name:
        return "corvil"
    return os.path.splitext(os.path.basename(path))[0]


def find_timestamp_column(df):
    candidates = [c for c in df.columns if c.lower() in ("timestamp", "time", "date", "datetime")]
    if candidates:
        return candidates[0]
    for c in df.columns:
        if "time" in c.lower() or "date" in c.lower():
            return c
    return None


def find_service_column(df):
    for c in df.columns:
        if c.lower() in ("service", "service_id", "test_id", "test", "name"):
            return c
    return None


def csv_analyze_and_insight(file_paths, api_key=None, model="gemini-2.5-flash", provider="google") -> Tuple[str, str, str]:
    """Analyze multiple CSVs for correlations and optionally call the LLM for insights.

    Returns (summary_csv_path, prompt_txt_path, llm_ndjson_path)
    """
    try:
        import pandas as pd
        import numpy as np
    except Exception:
        raise RuntimeError("pandas and numpy are required for csv analysis. Install with pip install pandas numpy")

    if isinstance(file_paths, str):
        file_paths = [file_paths]

    service_map = {}
    map_path = os.path.join(os.getcwd(), 'data', 'service_map.csv')
    if os.path.exists(map_path):
        try:
            import csv as _csv
            with open(map_path, newline='', encoding='utf-8') as mf:
                rd = _csv.DictReader(mf)
                for row in rd:
                    plt = (row.get('platform') or '').strip()
                    pid = (row.get('platform_service_id') or '').strip()
                    can = (row.get('canonical_service_id') or '').strip()
                    if not plt or not pid or not can:
                        continue
                    service_map.setdefault(plt, {})[pid] = can
        except Exception:
            service_map = {}

    records = []
    series_store = {}

    for path in file_paths:
        if not os.path.exists(path):
            raise RuntimeError(f"CSV file not found: {path}")
        platform = detect_platform_from_path(path)
        import pandas as _pd
        df = _pd.read_csv(path)

        ts_col = find_timestamp_column(df)
        svc_col = find_service_column(df)
        if ts_col is None or svc_col is None:
            raise RuntimeError(f"Could not detect timestamp or service column in {path}")

        df[ts_col] = _pd.to_datetime(df[ts_col], utc=True)

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if not numeric_cols:
            for c in df.columns:
                if c.lower() in ("value", "metric", "measurement"):
                    df[c] = _pd.to_numeric(df[c], errors="coerce")
                    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
                    break

        if not numeric_cols:
            continue

        platform_store = series_store.setdefault(platform, {})
        for svc, group in df.groupby(svc_col):
            svc = str(svc)
            canonical = service_map.get(platform, {}).get(svc)
            svc_key = canonical if canonical else svc
            svc_store = platform_store.setdefault(svc_key, {})
            g = group.set_index(ts_col).sort_index()
            g = g[numeric_cols].resample('H').mean()
            for col in numeric_cols:
                if col in svc_store:
                    existing = svc_store[col]
                    svc_store[col] = existing.combine_first(g[col])
                else:
                    svc_store[col] = g[col]

    platforms = list(series_store.keys())
    for i, p_a in enumerate(platforms):
        for p_b in platforms[i+1:]:
            services = set(series_store[p_a].keys()) & set(series_store[p_b].keys())
            for svc in services:
                metrics = set(series_store[p_a][svc].keys()) & set(series_store[p_b][svc].keys())
                for metric in metrics:
                    s_a = series_store[p_a][svc][metric]
                    s_b = series_store[p_b][svc][metric]
                    df_pair = _pd.concat([s_a.rename('a'), s_b.rename('b')], axis=1)
                    df_pair = df_pair.dropna()
                    samples = len(df_pair)
                    if samples < 2:
                        continue
                    pearson = df_pair['a'].corr(df_pair['b'], method='pearson')
                    spearman = df_pair['a'].corr(df_pair['b'], method='spearman')
                    try:
                        a_std = (df_pair['a'] - df_pair['a'].mean()).to_numpy()
                        b_std = (df_pair['b'] - df_pair['b'].mean()).to_numpy()
                        corr = np.correlate(a_std, b_std, mode='full')
                        lags = np.arange(-len(a_std)+1, len(a_std))
                        best_idx = int(np.argmax(corr))
                        best_lag = int(lags[best_idx])
                        best_corr = float(corr[best_idx])/(np.std(a_std)*np.std(b_std)*len(a_std)) if np.std(a_std) and np.std(b_std) else 0.0
                    except Exception:
                        best_lag = 0
                        best_corr = 0.0

                    rec = {
                        'service_id': svc,
                        'metric': metric,
                        'platform_a': p_a,
                        'platform_b': p_b,
                        'pearson_r': float(pearson) if pearson is not None else None,
                        'spearman_r': float(spearman) if spearman is not None else None,
                        'lag_hours': int(best_lag),
                        'lag_corr': float(best_corr),
                        'samples_overlap': int(samples),
                    }
                    records.append(rec)

    out_csv_dir = os.path.join(os.getcwd(), 'output', 'csv')
    os.makedirs(out_csv_dir, exist_ok=True)
    out_csv = os.path.join(out_csv_dir, 'correlations_summary.csv')
    import csv as _csv
    if records:
        keys = list(records[0].keys())
        with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
            writer = _csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for r in records:
                writer.writerow(r)

    prompt_lines = ["Service correlation summary:\n"]
    for r in records[:200]:
        prompt_lines.append(f"Service {r['service_id']}, metric {r['metric']}: {r['platform_a']} vs {r['platform_b']} -> pearson={r['pearson_r']}, spearman={r['spearman_r']}, lag_hours={r['lag_hours']}, samples={r['samples_overlap']}")

    prompt_text = "\n".join(prompt_lines)
    out_prompt = os.path.join(os.getcwd(), 'output', 'chat_prompt.txt')
    os.makedirs(os.path.dirname(out_prompt), exist_ok=True)
    with open(out_prompt, 'w', encoding='utf-8') as fh:
        fh.write(prompt_text)

    out_ndjson_dir = os.path.join(os.getcwd(), 'output', 'ndjson')
    os.makedirs(out_ndjson_dir, exist_ok=True)
    out_ndjson = os.path.join(out_ndjson_dir, 'insights.ndjson')

    llm_result_text = ''
    try:
        # defer import to avoid adding global dependency at module import time
        from . import ai_client
    except Exception:
        try:
            import ai_client
        except Exception:
            ai_client = None

    if ai_client and provider == 'google' and api_key:
        try:
            llm_result_text = ai_client.call_llm(provider=provider, api_key=api_key, prompt=prompt_text, model=model)
        except Exception as e:
            llm_result_text = f"LLM call failed: {e}"
    else:
        llm_result_text = "No LLM client available; only prompt generated."

    import json
    with open(out_ndjson, 'w', encoding='utf-8') as fh:
        rec = {'@timestamp': pd.Timestamp.utcnow().isoformat(), 'prompt': prompt_text, 'llm_text': llm_result_text}
        fh.write(json.dumps(rec) + "\n")

    return out_csv, out_prompt, out_ndjson
