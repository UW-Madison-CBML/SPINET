#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import shutil
import tarfile
from pathlib import Path

import pandas as pd
import json
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa

from dynamicmpnn.eval.inputs import PreparedState, parse_structure
from dynamicmpnn.eval.templates import _artifact_from_state


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def find_one(path: Path, pattern: str) -> Path:
    matches = sorted(path.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {pattern} in {path}, found {len(matches)}: "
            f"{[m.name for m in matches[:10]]}"
        )
    return matches[0]


def resolve_reference(source_batch: Path, value: str) -> Path:
    p = Path(value)
    if p.exists():
        return p

    q = source_batch / p
    if q.exists():
        return q

    raise FileNotFoundError(
        f"Reference PDB not found. Tried '{p}' and '{q}'"
    )


def prepare_from_existing_batch(
    source_batch: Path,
    temperature: str,
    out: Path,
    structure_kind: str,
    hardlink_references: bool,
) -> None:
    manifests = source_batch / "manifests"
    package_manifest = find_one(
        manifests, f"packages_{temperature}_*.tsv"
    )
    jobs_manifest = find_one(
        manifests, f"af3_jobs_{temperature}_*.tsv"
    )

    packages = pd.read_csv(package_manifest, sep="\t")
    jobs = pd.read_csv(jobs_manifest, sep="\t")

    required_pkg = {"domain", "package_tar"}
    required_jobs = {
        "domain", "state_id", "design_id", "sequence_length",
        "template_cif_name", "reference_pdb",
        "query_indices", "template_indices",
    }
    missing_pkg = required_pkg - set(packages.columns)
    missing_jobs = required_jobs - set(jobs.columns)
    if missing_pkg:
        raise ValueError(
            f"{package_manifest}: missing columns {sorted(missing_pkg)}"
        )
    if missing_jobs:
        raise ValueError(
            f"{jobs_manifest}: missing columns {sorted(missing_jobs)}"
        )

    if "structure_kind" in jobs.columns:
        observed = set(jobs["structure_kind"].astype(str).unique())
        if observed != {structure_kind}:
            raise ValueError(
                f"{jobs_manifest}: structure_kind values are {sorted(observed)}, "
                f"expected only '{structure_kind}'"
            )

    if structure_kind == "target":
        out_templates = out / "templates"
        out_references = out / "references"
        out_manifest_name = f"assets_{temperature}.tsv"
    else:
        out_templates = out / "decoys" / "templates"
        out_references = out / "decoys" / "references"
        out_manifest_name = f"decoy_assets_{temperature}.tsv"

    out_manifests = out / "manifests"
    out_manifests.mkdir(parents=True, exist_ok=True)

    asset_rows = []

    for i, pkg in packages.sort_values("domain").reset_index(drop=True).iterrows():
        domain = str(pkg["domain"])
        package_tar = Path(str(pkg["package_tar"]))
        if not package_tar.is_absolute():
            package_tar = source_batch / package_tar
        if not package_tar.exists():
            raise FileNotFoundError(
                f"{domain}: package tar not found: {package_tar}"
            )

        domain_jobs = jobs[
            jobs["domain"].astype(str) == domain
        ].copy()
        if domain_jobs.empty:
            raise ValueError(f"{domain}: no job rows")

        state_rows = (
            domain_jobs
            .sort_values(["state_id", "design_id"])
            .drop_duplicates(subset=["state_id"])
        )

        template_dir = out_templates / domain
        reference_dir = out_references / domain
        template_dir.mkdir(parents=True, exist_ok=True)
        reference_dir.mkdir(parents=True, exist_ok=True)

        wanted_cifs = set(state_rows["template_cif_name"].astype(str))

        with tarfile.open(package_tar, "r:gz") as tf:
            members = {
                Path(m.name).name: m
                for m in tf.getmembers()
                if m.isfile()
            }

            for cif_name in wanted_cifs:
                if cif_name not in members:
                    raise FileNotFoundError(
                        f"{domain}: {cif_name} missing from {package_tar}"
                    )

                dst = template_dir / cif_name
                if not dst.exists():
                    fh = tf.extractfile(members[cif_name])
                    if fh is None:
                        raise OSError(
                            f"Could not read {cif_name} from {package_tar}"
                        )
                    with open(dst, "wb") as out_f:
                        shutil.copyfileobj(fh, out_f)

        for _, row in state_rows.iterrows():
            state_id = str(row["state_id"])
            cif_name = str(row["template_cif_name"])

            src_ref = resolve_reference(
                source_batch,
                str(row["reference_pdb"]),
            )
            dst_ref = reference_dir / src_ref.name

            if hardlink_references:
                link_or_copy(src_ref, dst_ref)
            elif not dst_ref.exists():
                shutil.copy2(src_ref, dst_ref)

            asset = {
                "domain": domain,
                "temperature": str(temperature),
                "state_id": state_id,
                "structure_kind": structure_kind,
                "sequence_length": int(row["sequence_length"]),
                "template_cif_name": cif_name,
                "template_cif": str(
                    (template_dir / cif_name).relative_to(out)
                ),
                "reference_pdb": str(dst_ref.relative_to(out)),
                "query_indices": str(row["query_indices"]),
                "template_indices": str(row["template_indices"]),
                "source_batch": str(source_batch),
                "source_package_tar": str(pkg["package_tar"]),
            }

            for col in (
                "decoy_domain",
                "decoy_state",
                "max_target_decoy_tm",
            ):
                if col in row.index and pd.notna(row[col]):
                    asset[col] = row[col]

            asset_rows.append(asset)

        print(
            f"[{i + 1}/{len(packages)}] cached "
            f"{structure_kind} {domain}"
        )

    assets = pd.DataFrame(asset_rows)
    if assets.empty:
        raise ValueError("No assets were created")

    assets = assets.sort_values(
        ["domain", "state_id"]
    ).reset_index(drop=True)

    if structure_kind == "decoy":
        counts = assets.groupby("domain").size()
        bad = counts[counts != 1]
        if not bad.empty:
            raise ValueError(
                "Expected exactly one decoy state per domain; "
                f"bad domains: {bad.head(10).to_dict()}"
            )

    out_path = out_manifests / out_manifest_name
    assets.to_csv(
        out_path,
        sep="\t",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )

    print()
    print(
        f"Cached {assets['domain'].nunique()} domains / "
        f"{len(assets)} {structure_kind} states"
    )
    print(out_path)



RESNAME_MAP = {"HSD": "HIS", "HSE": "HIS", "HSP": "HIS"}


# ---------------------------------------------------------------------
# Decoy bootstrap: build decoy assets straight from a decoy map, without
# needing an existing decoy batch to extract them from. Ported from the
# earlier version of this script, whose target path resolved package
# tarballs relative to the working directory; that bug is not in here.
# ---------------------------------------------------------------------


def normalize_pdb_resnames(src: Path, dst: Path) -> None:
    lines = []
    for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith(("ATOM  ", "HETATM")):
            line = raw.ljust(80)
            resname = line[17:20].strip().upper()
            canonical = RESNAME_MAP.get(resname, resname)
            if canonical != resname:
                line = line[:17] + f"{canonical:>3}" + line[20:]
                raw = line.rstrip()
        lines.append(raw)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_single_protein_chain(pdb_path: Path) -> str:
    model = next(PDBParser(QUIET=True).get_structure("state", pdb_path).get_models())
    chains = [
        str(chain.id)
        for chain in model.get_chains()
        if any(is_aa(r, standard=False) for r in chain.get_residues())
    ]
    if len(chains) != 1:
        raise ValueError(f"{pdb_path}: expected one protein chain, found {chains}")
    return chains[0]


def parse_indices(value: str) -> tuple[int, ...]:
    return tuple(int(x) for x in json.loads(value))


def resolve_decoy_pdb(raw_path: str, selected_pdb_dir: Path | None) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    if selected_pdb_dir is not None:
        q = selected_pdb_dir / p.name
        if q.exists():
            return q
    raise FileNotFoundError(f"Decoy PDB not found: {raw_path}")


def prepare_decoy_artifact(source_pdb: Path, target_domain: str, work_dir: Path):
    normalized = work_dir / f"{target_domain}__ensemble_decoy__source.pdb"
    normalize_pdb_resnames(source_pdb, normalized)
    chain_id = detect_single_protein_chain(normalized)

    parsed = parse_structure(
        name=f"{target_domain}__ensemble_decoy",
        pdb_path=normalized,
        chain_id=chain_id,
    )
    target = parsed.target_chain
    full_mapping = tuple(range(len(target.sequence)))

    prepared = PreparedState(
        name=f"{target_domain}__ensemble_decoy",
        pdb_path=normalized,
        chain_id=chain_id,
        sequence=target.sequence,
        aligned_sequence=target.sequence,
        residues_3=target.residues_3,
        residue_numbers=target.residue_numbers,
        residue_insertions=target.residue_insertions,
        coords=target.coords,
        query_indices=full_mapping,
        template_indices=full_mapping,
        context_chains=parsed.context_chains,
        pyg_data=None,
    )
    artifact = _artifact_from_state(
        prepared,
        structure_kind="decoy",
        output_dir=work_dir,
    )
    return artifact, len(target.sequence)




def prepare_decoy_assets(args) -> None:
    target_assets_path = (
        args.out / "manifests" / f"assets_{args.temperature}.tsv"
    )
    if not target_assets_path.exists():
        raise FileNotFoundError(
            f"{target_assets_path} not found. "
            "Target shared assets must exist before preparing decoys."
        )

    target_assets = pd.read_csv(target_assets_path, sep="\t")
    target_assets = target_assets[
        target_assets["temperature"].astype(str) == str(args.temperature)
    ].copy()

    decoys = pd.read_csv(args.decoy_map)
    required = {
        "target_domain", "decoy_domain", "decoy_state", "decoy_pdb",
        "target_length", "decoy_length", "max_target_decoy_tm",
    }
    missing = required - set(decoys.columns)
    if missing:
        raise ValueError(f"Decoy map missing columns: {sorted(missing)}")
    if decoys["target_domain"].astype(str).duplicated().any():
        raise ValueError("Duplicate target_domain values in decoy map")
    if (pd.to_numeric(decoys["max_target_decoy_tm"]) >= 0.4).any():
        raise ValueError("Decoy map contains max_target_decoy_tm >= 0.4")

    template_root = args.out / "decoys" / "templates"
    reference_root = args.out / "decoys" / "references"
    manifest_root = args.out / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = []

    for i, row in enumerate(
        decoys.sort_values("target_domain").to_dict("records"), 1
    ):
        domain = str(row["target_domain"])

        try:
            target_rows = target_assets[
                target_assets["domain"].astype(str) == domain
            ].copy()
            if target_rows.empty:
                raise ValueError(f"{domain}: no target shared assets")

            qvals = {
                parse_indices(str(x))
                for x in target_rows["query_indices"]
            }
            tvals = {
                parse_indices(str(x))
                for x in target_rows["template_indices"]
            }
            lvals = {
                int(x)
                for x in target_rows["sequence_length"]
            }

            if len(qvals) != 1:
                raise ValueError(f"{domain}: query_indices differ across target states")
            if len(tvals) != 1:
                raise ValueError(f"{domain}: template_indices differ across target states")
            if len(lvals) != 1:
                raise ValueError(f"{domain}: sequence_length differs across target states")

            qidx = next(iter(qvals))
            tidx = next(iter(tvals))
            seq_length = next(iter(lvals))

            if len(qidx) != len(tidx):
                raise ValueError(f"{domain}: query/template mapping lengths differ")

            source_pdb = resolve_decoy_pdb(
                str(row["decoy_pdb"]),
                args.selected_pdb_dir,
            )

            template_dir = template_root / domain
            reference_dir = reference_root / domain
            work_dir = template_dir / "_prep"
            template_dir.mkdir(parents=True, exist_ok=True)
            reference_dir.mkdir(parents=True, exist_ok=True)
            work_dir.mkdir(parents=True, exist_ok=True)

            artifact, decoy_length = prepare_decoy_artifact(
                source_pdb,
                domain,
                work_dir,
            )

            if not tidx:
                raise ValueError(f"{domain}: empty mapping")
            if max(tidx) >= decoy_length:
                raise ValueError(
                    f"{domain}: decoy length {decoy_length} "
                    f"cannot satisfy max template index {max(tidx)}"
                )

            cif_name = f"{domain}__ensemble_decoy__decoy.cif"
            ref_name = f"{domain}__ensemble_decoy__decoy.pdb"
            final_cif = template_dir / cif_name
            final_ref = reference_dir / ref_name

            shutil.copy2(artifact.mmcif_path, final_cif)
            shutil.copy2(artifact.pdb_path, final_ref)
            shutil.rmtree(work_dir, ignore_errors=True)

            rows.append({
                "domain": domain,
                "temperature": str(args.temperature),
                "state_id": "ensemble_decoy",
                "structure_kind": "decoy",
                "sequence_length": seq_length,
                "decoy_length": decoy_length,
                "decoy_domain": str(row["decoy_domain"]),
                "decoy_state": str(row["decoy_state"]),
                "max_target_decoy_tm": float(row["max_target_decoy_tm"]),
                "template_cif_name": cif_name,
                "template_cif": str(final_cif.relative_to(args.out)),
                "reference_pdb": str(final_ref.relative_to(args.out)),
                "query_indices": json.dumps(list(qidx)),
                "template_indices": json.dumps(list(tidx)),
            })

            print(
                f"[{i}/{len(decoys)}] cached decoy {domain} -> "
                f"{row['decoy_domain']}/{row['decoy_state']}"
            )

        except Exception as exc:
            failures.append({"domain": domain, "error": repr(exc)})
            print(f"[{i}/{len(decoys)}] FAILED decoy {domain}: {exc}")

    assets = pd.DataFrame(rows)
    failures_df = pd.DataFrame(failures)

    if not assets.empty:
        assets = assets.sort_values("domain").reset_index(drop=True)

    out_path = manifest_root / f"decoy_assets_{args.temperature}.tsv"
    failure_path = manifest_root / f"decoy_asset_failures_{args.temperature}.csv"

    assets.to_csv(out_path, sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)
    failures_df.to_csv(failure_path, index=False)

    print()
    print(f"Cached decoy assets: {len(assets)} domains")
    print(f"Failures: {len(failures_df)}")
    print(out_path)
    print(failure_path)




def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Create the reusable AF3 pullback assets that every method shares.\n\n"
            "Two ways in:\n"
            "  --source-batch   extract them from a batch that already has them\n"
            "  --decoy-map      build decoy assets from a decoy map (bootstrap,\n"
            "                   needs the target assets in --out already)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--structure-kind", choices=["target", "decoy"], default="target")
    p.add_argument("--source-batch", type=Path,
                   help="Batch to extract assets from")
    p.add_argument("--decoy-map", type=Path,
                   help="decoy_map_<T>.csv from build_decoy_map_foldseek.py")
    p.add_argument("--selected-pdb-dir", type=Path,
                   help="Directory of chosen decoy PDBs, used with --decoy-map")
    p.add_argument("--temperature", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hardlink-references", action="store_true")
    args = p.parse_args()

    if args.decoy_map is not None:
        if args.structure_kind != "decoy":
            p.error("--decoy-map only applies to --structure-kind decoy")
        if args.source_batch is not None:
            p.error("pass either --decoy-map or --source-batch, not both")
        prepare_decoy_assets(args)
        return

    if args.source_batch is None:
        p.error("pass --source-batch, or --decoy-map to bootstrap decoy assets")
    prepare_from_existing_batch(
        source_batch=args.source_batch,
        temperature=str(args.temperature),
        out=args.out,
        structure_kind=args.structure_kind,
        hardlink_references=args.hardlink_references,
    )


if __name__ == "__main__":
    main()
