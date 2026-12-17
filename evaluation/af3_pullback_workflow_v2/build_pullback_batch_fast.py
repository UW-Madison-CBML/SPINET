#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from dynamicmpnn.eval.af3 import write_af3_jsons
from dynamicmpnn.eval.types import AF3JobSpec, AF3ProteinSpec


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_selected_sequences(path: Path, method: str, temperature: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"domain", "method", "design_id", "sequence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df = df[df["method"].astype(str) == method].copy()
    if "temperature" in df.columns:
        df = df[df["temperature"].astype(str) == temperature].copy()
    if df.empty:
        raise ValueError(f"No rows for method={method}, temperature={temperature}")
    return df


def requested_domains(
    df: pd.DataFrame,
    domains_file: Path | None,
    max_domains: int | None,
) -> list[str]:
    domains = sorted(df["domain"].astype(str).unique())
    if domains_file:
        requested = {
            x.strip()
            for x in domains_file.read_text().splitlines()
            if x.strip()
        }
        domains = [d for d in domains if d in requested]
    if max_domains is not None:
        domains = domains[:max_domains]
    return domains


def parse_indices(value: str) -> tuple[int, ...]:
    return tuple(int(x) for x in json.loads(value))


def build_one_domain(
    domain,
    temperature,
    method,
    seq_records,
    asset_records,
    assets_root,
    out_root,
    compresslevel,
    structure_kind,
):
    assets_root = Path(assets_root)
    out_root = Path(out_root)
    package_dir = out_root / "packages"
    reference_dir = out_root / "references"

    asset_records = sorted(asset_records, key=lambda x: str(x["state_id"]))
    if not asset_records:
        raise ValueError(f"{domain}: no cached {structure_kind} states")

    seq_length = int(asset_records[0]["sequence_length"])
    if any(int(a["sequence_length"]) != seq_length for a in asset_records):
        raise ValueError(f"{domain}: inconsistent cached sequence lengths")

    with tempfile.TemporaryDirectory(
        prefix=f"{domain}_{structure_kind}_fast_"
    ) as tmp_name:
        tmp = Path(tmp_name)
        inputs_dir = tmp / "inputs"
        inputs_dir.mkdir()
        templates = {}

        for a in asset_records:
            state_id = str(a["state_id"])
            cif_name = str(a["template_cif_name"])
            src_cif = assets_root / str(a["template_cif"])
            dst_cif = inputs_dir / cif_name
            link_or_copy(src_cif, dst_cif)

            src_ref = assets_root / str(a["reference_pdb"])
            dst_ref = reference_dir / domain / src_ref.name
            link_or_copy(src_ref, dst_ref)

            templates[state_id] = {
                "cif": dst_cif,
                "reference_pdb": dst_ref,
                "query_indices": parse_indices(str(a["query_indices"])),
                "template_indices": parse_indices(str(a["template_indices"])),
            }

        jobs = []
        detailed_rows = []

        for row in sorted(seq_records, key=lambda x: str(x["design_id"])):
            sequence = str(row["sequence"]).strip().upper()
            design_id = str(row["design_id"])

            if len(sequence) != seq_length:
                raise ValueError(
                    f"{domain}/{design_id}: sequence length {len(sequence)} "
                    f"!= native length {seq_length}"
                )

            sequence_id = f"{domain}__{design_id}"

            for state_id in sorted(templates):
                template = templates[state_id]
                job_name = (
                    f"{domain}__{design_id}__{state_id}__{structure_kind}"
                )

                protein = AF3ProteinSpec(
                    entity_id="A",
                    sequence=sequence,
                    template_mmcif=Path(template["cif"].name),
                    query_indices=template["query_indices"],
                    template_indices=template["template_indices"],
                    use_msa=False,
                )

                jobs.append(
                    AF3JobSpec(
                        job_name=job_name,
                        sequence_id=sequence_id,
                        state_name=state_id,
                        structure_kind=structure_kind,
                        input_dir=inputs_dir,
                        json_path=inputs_dir / f"{job_name}.json",
                        output_dir=Path("af3_output") / job_name,
                        proteins=(protein,),
                        model_seeds=(1,),
                        predicted_target_chain_id="A",
                    )
                )

                detail = {
                    "job_name": job_name,
                    "domain": domain,
                    "temperature": temperature,
                    "method": method,
                    "design_id": design_id,
                    "sequence_id": sequence_id,
                    "state_id": state_id,
                    "structure_kind": structure_kind,
                    "sequence": sequence,
                    "sequence_length": len(sequence),
                    "reference_pdb": str(
                        template["reference_pdb"].relative_to(out_root)
                    ),
                    "template_cif_name": template["cif"].name,
                    "query_indices": json.dumps(
                        list(template["query_indices"])
                    ),
                    "template_indices": json.dumps(
                        list(template["template_indices"])
                    ),
                }

                # Preserve decoy provenance if available.
                asset_row = next(
                    a for a in asset_records
                    if str(a["state_id"]) == state_id
                )
                for key in (
                    "decoy_domain",
                    "decoy_state",
                    "max_target_decoy_tm",
                ):
                    if key in asset_row:
                        detail[key] = asset_row[key]

                detailed_rows.append(detail)

        write_af3_jsons(tuple(jobs))

        suffix = "" if structure_kind == "target" else "_decoy"
        package_id = f"{temperature}__{method}{suffix}__{domain}"

        package_dir.mkdir(parents=True, exist_ok=True)
        package_tar = package_dir / f"{package_id}.tar.gz"

        with tarfile.open(
            package_tar,
            "w:gz",
            compresslevel=compresslevel,
        ) as tf:
            for path in sorted(inputs_dir.iterdir()):
                tf.add(path, arcname=f"inputs/{path.name}", recursive=False)

        package_row = {
            "package_id": package_id,
            "domain": domain,
            "temperature": temperature,
            "method": method,
            "structure_kind": structure_kind,
            "n_sequences": len(
                {str(r["design_id"]) for r in seq_records}
            ),
            "n_states": len(asset_records),
            "n_af3_jobs": len(jobs),
            "sequence_length": seq_length,
            "total_residue_work": len(jobs) * seq_length,
            "package_tar": str(package_tar.relative_to(out_root)),
        }

        return package_row, detailed_rows


def main() -> None:
    p = argparse.ArgumentParser(
        description="Fast AF3 pullback packager using cached target or decoy assets."
    )
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--sequences", type=Path, required=True)
    p.add_argument("--temperature", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--structure-kind", choices=["target", "decoy"], default="target")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--domains-file", type=Path)
    p.add_argument("--max-domains", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--compresslevel",
        type=int,
        default=6,
        choices=range(1, 10),
    )
    args = p.parse_args()

    seq_df = load_selected_sequences(
        args.sequences,
        args.method,
        str(args.temperature),
    )
    domains = requested_domains(
        seq_df,
        args.domains_file,
        args.max_domains,
    )

    if args.structure_kind == "target":
        assets_path = (
            args.assets_dir
            / "manifests"
            / f"assets_{args.temperature}.tsv"
        )
    else:
        assets_path = (
            args.assets_dir
            / "manifests"
            / f"decoy_assets_{args.temperature}.tsv"
        )

    assets = pd.read_csv(assets_path, sep="\t")
    assets = assets[
        assets["temperature"].astype(str) == str(args.temperature)
    ].copy()

    if "structure_kind" in assets.columns:
        assets = assets[
            assets["structure_kind"].astype(str) == args.structure_kind
        ].copy()

    available = set(assets["domain"].astype(str))
    missing = [d for d in domains if d not in available]

    # For decoys, it is expected that the frozen decoy benchmark may be a
    # strict subset of the selected sequence set. Restrict to available decoys.
    if missing and args.structure_kind == "target":
        raise FileNotFoundError(
            f"{len(missing)} requested domains have no cached assets; "
            f"first: {missing[:10]}"
        )
    elif missing:
        print(
            f"Warning: {len(missing)} requested domains have no decoy asset "
            f"and will be skipped; first: {missing[:10]}"
        )
        domains = [d for d in domains if d in available]

    for d in [
        args.out / "manifests",
        args.out / "packages",
        args.out / "references",
    ]:
        d.mkdir(parents=True, exist_ok=True)

    seq_by_domain = {
        d: seq_df[
            seq_df["domain"].astype(str) == d
        ].to_dict("records")
        for d in domains
    }
    assets_by_domain = {
        d: assets[
            assets["domain"].astype(str) == d
        ].to_dict("records")
        for d in domains
    }

    package_rows, detailed_rows, failures = [], [], []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        future_to_domain = {
            ex.submit(
                build_one_domain,
                d,
                str(args.temperature),
                args.method,
                seq_by_domain[d],
                assets_by_domain[d],
                str(args.assets_dir),
                str(args.out),
                args.compresslevel,
                args.structure_kind,
            ): d
            for d in domains
        }

        done = 0
        for future in as_completed(future_to_domain):
            domain = future_to_domain[future]
            done += 1
            try:
                package_row, detail_rows = future.result()
                package_rows.append(package_row)
                detailed_rows.extend(detail_rows)
                print(f"[{done}/{len(domains)}] built {domain}")
            except Exception as exc:
                failures.append(
                    {"domain": domain, "error": repr(exc)}
                )
                print(
                    f"[{done}/{len(domains)}] FAILED {domain}: {exc}"
                )

    packages = pd.DataFrame(package_rows)
    details = pd.DataFrame(detailed_rows)
    failures_df = pd.DataFrame(failures)

    if not packages.empty:
        packages = (
            packages.sort_values("domain")
            .reset_index(drop=True)
        )
    if not details.empty:
        details = (
            details.sort_values(
                ["domain", "design_id", "state_id"]
            )
            .reset_index(drop=True)
        )
    if not failures_df.empty:
        failures_df = (
            failures_df.sort_values("domain")
            .reset_index(drop=True)
        )

    manifest_dir = args.out / "manifests"
    suffix = "" if args.structure_kind == "target" else "_decoy"

    packages_path = (
        manifest_dir
        / f"packages_{args.temperature}_{args.method}{suffix}.tsv"
    )
    details_path = (
        manifest_dir
        / f"af3_jobs_{args.temperature}_{args.method}{suffix}.tsv"
    )
    failures_path = (
        manifest_dir
        / f"build_failures_{args.temperature}_{args.method}{suffix}.csv"
    )

    packages.to_csv(
        packages_path,
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )
    details.to_csv(
        details_path,
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )
    failures_df.to_csv(failures_path, index=False)

    print(
        f"\nBuilt {len(packages)} packages, "
        f"{len(details)} AF3 folds, "
        f"{len(failures_df)} failures"
    )
    print(packages_path)
    print(details_path)
    print(failures_path)


if __name__ == "__main__":
    main()
