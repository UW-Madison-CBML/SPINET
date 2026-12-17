#!/usr/bin/env python3
"""Select a small, reproducible set of predicted sequences per protein/domain.

The script processes one prediction CSV at a time and writes a standardized
manifest for downstream AF3 pullback jobs. It supports different models,
temperatures, protein lengths, numbers of windows, and common column-name
variants. If window start/end columns are available, selected sequences are
spread across the trajectory; otherwise source-row order is used as a fallback.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "domain": ("domain", "pdb"),
    "sequence": ("sequence", "seq", "predicted_sequence"),
    "start_idx": ("start_idx", "window_start", "start_frame"),
    "end_idx": ("end_idx", "window_end", "end_frame"),
}


def resolve_column(df: pd.DataFrame, requested: str | None, canonical: str, required: bool) -> str | None:
    if requested:
        if requested not in df.columns:
            raise ValueError(f"Column '{requested}' was requested for {canonical}, but is absent from the CSV")
        return requested
    matches = [name for name in COLUMN_ALIASES[canonical] if name in df.columns]
    if len(matches) > 1:
        raise ValueError(f"Multiple possible columns found for {canonical}: {matches}; specify one explicitly")
    if matches:
        return matches[0]
    if required:
        raise ValueError(f"Could not find a {canonical} column; tried {COLUMN_ALIASES[canonical]}")
    return None


def evenly_spaced_positions(n_items: int, n_select: int) -> np.ndarray:
    """Return deterministic, approximately evenly spaced integer positions."""
    if n_items <= 0 or n_select <= 0:
        return np.array([], dtype=int)
    if n_items <= n_select:
        return np.arange(n_items, dtype=int)
    targets = np.linspace(0, n_items - 1, n_select)
    selected: list[int] = []
    available = set(range(n_items))
    for target in targets:
        idx = min(available, key=lambda i: (abs(i - target), i))
        selected.append(idx)
        available.remove(idx)
    return np.array(sorted(selected), dtype=int)


def normalize_predictions(
    df: pd.DataFrame,
    domain_col: str,
    sequence_col: str,
    start_col: str | None,
    end_col: str | None,
) -> pd.DataFrame:
    out = pd.DataFrame({
        "domain": df[domain_col].astype(str).str.strip(),
        "sequence": df[sequence_col].astype(str).str.strip().str.upper(),
        "source_row": np.arange(len(df), dtype=int),
    })
    if out["domain"].eq("").any() or out["sequence"].eq("").any():
        raise ValueError("Empty domain or sequence values were found")
    if start_col is not None and end_col is not None:
        out["start_idx"] = pd.to_numeric(df[start_col], errors="raise").astype(int)
        out["end_idx"] = pd.to_numeric(df[end_col], errors="raise").astype(int)
        if (out["end_idx"] <= out["start_idx"]).any():
            raise ValueError("Every window must satisfy end_idx > start_idx")
    elif start_col is not None or end_col is not None:
        raise ValueError("Window start and end columns must either both be present or both be absent")
    return out


def filter_split(df: pd.DataFrame, split_csv: Path | None, split_label: str) -> pd.DataFrame:
    if split_csv is None:
        return df
    split = pd.read_csv(split_csv)
    if not {"domain", "split"}.issubset(split.columns):
        raise ValueError("Split CSV must contain columns 'domain' and 'split'")
    allowed = set(split.loc[split["split"].astype(str) == split_label, "domain"].astype(str))
    predicted = set(df["domain"])
    extra = predicted - allowed
    missing = allowed - predicted
    if extra:
        preview = sorted(extra)[:10]
        raise ValueError(f"Prediction CSV contains {len(extra)} domains outside split='{split_label}': {preview}")
    if missing:
        print(f"Warning: {len(missing)} {split_label} domains have no predictions in this CSV")
    return df[df["domain"].isin(allowed)].copy()


def collapse_duplicate_sequences(group: pd.DataFrame, use_windows: bool) -> pd.DataFrame:
    """Keep one representative occurrence per unique sequence and count duplicates."""
    rows = []
    for sequence, duplicates in group.groupby("sequence", sort=False):
        duplicates = duplicates.sort_values("start_idx" if use_windows else "source_row")
        representative = duplicates.iloc[len(duplicates) // 2]
        row = representative.to_dict()
        row["sequence"] = sequence
        row["duplicate_count"] = len(duplicates)
        rows.append(row)
    unique = pd.DataFrame(rows)
    sort_col = "start_idx" if use_windows else "source_row"
    return unique.sort_values([sort_col, "source_row"]).reset_index(drop=True)


def validate_sequence_lengths(group: pd.DataFrame, domain: str) -> None:
    lengths = group["sequence"].str.len().unique()
    if len(lengths) != 1:
        raise ValueError(f"{domain} has inconsistent predicted sequence lengths: {sorted(lengths.tolist())}")


def select_sequences(df: pd.DataFrame, method: str, temperature: str, n_per_domain: int) -> pd.DataFrame:
    if n_per_domain < 1:
        raise ValueError("n_per_domain must be at least 1")
    use_windows = {"start_idx", "end_idx"}.issubset(df.columns)
    selected_rows = []
    for domain, group in df.groupby("domain", sort=True):
        validate_sequence_lengths(group, domain)
        unique = collapse_duplicate_sequences(group, use_windows=use_windows)
        positions = evenly_spaced_positions(len(unique), min(n_per_domain, len(unique)))
        chosen = unique.iloc[positions].copy().reset_index(drop=True)
        for rank, row in chosen.iterrows():
            start_idx = int(row["start_idx"]) if use_windows else None
            end_idx = int(row["end_idx"]) if use_windows else None
            selected_rows.append({
                "domain": domain,
                "temperature": temperature,
                "method": method,
                "design_id": f"{method}_{rank:02d}",
                "window_id": f"{start_idx}_{end_idx}" if use_windows else f"row_{int(row['source_row'])}",
                "start_idx": start_idx,
                "end_idx": end_idx,
                "sequence": row["sequence"],
                "sequence_length": len(row["sequence"]),
                "duplicate_count": int(row["duplicate_count"]),
                "source_row": int(row["source_row"]),
                "selection_basis": "window_position" if use_windows else "source_row",
            })
    return pd.DataFrame(selected_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Prediction CSV to process")
    parser.add_argument("--method", required=True, help="Model/method label, e.g. sheaf or mlp")
    parser.add_argument("--temperature", required=True, help="Trajectory temperature label, e.g. 320 or 450")
    parser.add_argument("--out", type=Path, required=True, help="Output standardized manifest CSV")
    parser.add_argument("--n-per-domain", type=int, default=5, help="Maximum selected unique sequences per domain")
    parser.add_argument("--split-csv", type=Path, default=None, help="Optional topology split CSV")
    parser.add_argument("--split-label", default="test", help="Split to retain when --split-csv is supplied")
    parser.add_argument("--domain-col", default=None, help="Override domain column name")
    parser.add_argument("--sequence-col", default=None, help="Override sequence column name")
    parser.add_argument("--start-col", default=None, help="Override window-start column name")
    parser.add_argument("--end-col", default=None, help="Override window-end column name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(args.csv)
    domain_col = resolve_column(raw, args.domain_col, "domain", required=True)
    sequence_col = resolve_column(raw, args.sequence_col, "sequence", required=True)
    start_col = resolve_column(raw, args.start_col, "start_idx", required=False)
    end_col = resolve_column(raw, args.end_col, "end_idx", required=False)
    normalized = normalize_predictions(raw, domain_col, sequence_col, start_col, end_col)
    normalized = filter_split(normalized, args.split_csv, args.split_label)
    selected = select_sequences(normalized, method=args.method, temperature=str(args.temperature), n_per_domain=args.n_per_domain)
    selected["source_csv"] = args.csv.name
    args.out.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.out, index=False)
    print("Sequence selection complete")
    print(f"Input rows: {len(raw)}")
    print(f"Selected domains: {selected['domain'].nunique()}")
    print(f"Selected sequences: {len(selected)}")
    print(f"Window-aware selection: {start_col is not None}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
