#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, random, re, shutil, subprocess, sys
from pathlib import Path

STATE_RE = re.compile(r"^(?P<domain>.+)__state_(?P<state>\d+)__target\.pdb$")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--references-root", type=Path, required=True)
    p.add_argument("--decoy-map", type=Path, required=True)
    p.add_argument("--failures", type=Path, required=True)
    p.add_argument("--selected-pdb-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--usalign", default="USalign")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tm-cutoff", type=float, default=0.4)
    p.add_argument("--n-states", type=int, default=5)
    p.add_argument("--max-candidate-domains", type=int, default=0)
    return p.parse_args()

def discover_domains(root, n_states):
    domains = {}
    for pdb in sorted(root.rglob("*__state_*__target.pdb")):
        m = STATE_RE.match(pdb.name)
        if not m: continue
        domains.setdefault(m.group("domain"), []).append((int(m.group("state")), pdb))
    expected = list(range(n_states))
    out = {}
    for d, pairs in domains.items():
        pairs = sorted(pairs)
        if [i for i,_ in pairs] == expected:
            out[d] = [p for _,p in pairs]
    return out

def ca_count(pdb):
    seen=set()
    for line in pdb.read_text(errors="replace").splitlines():
        if not line.startswith(("ATOM  ","HETATM")): continue
        if len(line) < 27 or line[12:16].strip() != "CA": continue
        if line[16:17] not in (" ","A","1"): continue
        seen.add((line[21:22],line[22:26],line[26:27]))
    return len(seen)

def parse_usalign_scores(stdout):
    vals=[]
    for line in stdout.splitlines():
        m=re.match(r"\s*TM-score=\s*([0-9]*\.?[0-9]+)",line)
        if m: vals.append(float(m.group(1)))
    if len(vals)<2:
        raise RuntimeError("Could not parse two TM-scores:\n"+stdout[-4000:])
    return vals[0], vals[1]

def run_usalign_target_norm(exe, target, decoy):
    p=subprocess.run([exe,str(target),str(decoy)],capture_output=True,text=True)
    if p.returncode != 0:
        raise RuntimeError(f"US-align failed ({p.returncode})\n{p.stderr[-4000:]}")
    return parse_usalign_scores(p.stdout)[0]

def read_csv(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def load_failures(path):
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]

def write_manifest(path, rows, n_states):
    fields=["target_domain","decoy_domain","decoy_state","decoy_pdb","target_length","decoy_length"]
    fields += [f"tm_state_{k:02d}" for k in range(n_states)]
    fields += ["max_target_decoy_tm","n_candidate_domains_tried","seed","tm_cutoff","tm_metric","foldseek_alignment_type","selection_backend"]
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for row in sorted(rows,key=lambda r:r["target_domain"]):
            w.writerow({k:row.get(k,"") for k in fields})

def main():
    args=parse_args()
    exe = shutil.which(args.usalign) if "/" not in args.usalign else args.usalign
    if exe is None or not Path(exe).exists():
        raise FileNotFoundError(f"US-align not found: {args.usalign}")

    domains=discover_domains(args.references_root,args.n_states)
    existing=read_csv(args.decoy_map)
    existing_by={r["target_domain"]:r for r in existing}
    failures=[d for d in load_failures(args.failures) if d not in existing_by]

    print(f"Complete {args.n_states}-state domains: {len(domains)}")
    print(f"Existing successful decoys: {len(existing)}")
    print(f"Failed targets to fill: {len(failures)}")

    missing=[d for d in failures if d not in domains]
    if missing:
        raise RuntimeError("Missing complete references for:\n"+"\n".join(missing))

    lengths={d:[ca_count(p) for p in states] for d,states in domains.items()}
    args.selected_pdb_dir.mkdir(parents=True,exist_ok=True)

    new_rows=[]
    still_failed=[]

    for i,target_domain in enumerate(failures,1):
        target_states=domains[target_domain]
        target_len=max(lengths[target_domain])
        local_seed=args.seed+sum((j+1)*ord(c) for j,c in enumerate(target_domain))
        rng=random.Random(local_seed)

        candidates=[d for d in domains if d != target_domain]
        rng.shuffle(candidates)
        if args.max_candidate_domains>0:
            candidates=candidates[:args.max_candidate_domains]

        found=None
        tried=0
        for decoy_domain in candidates:
            tried += 1
            order=list(range(args.n_states))
            rng.shuffle(order)

            for decoy_state_idx in order:
                decoy_pdb=domains[decoy_domain][decoy_state_idx]
                decoy_len=lengths[decoy_domain][decoy_state_idx]
                if decoy_len < target_len:
                    continue

                tms=[]
                bad=False
                for target_pdb in target_states:
                    tm=run_usalign_target_norm(str(exe),target_pdb,decoy_pdb)
                    tms.append(tm)
                    if tm >= args.tm_cutoff:
                        bad=True
                        break
                if bad or len(tms)!=args.n_states:
                    continue

                dst=args.selected_pdb_dir / f"{target_domain}__decoy__{decoy_domain}__state_{decoy_state_idx:02d}.pdb"
                shutil.copy2(decoy_pdb,dst)

                found={
                    "target_domain":target_domain,
                    "decoy_domain":decoy_domain,
                    "decoy_state":f"state_{decoy_state_idx:02d}",
                    "decoy_pdb":str(dst.resolve()),
                    "target_length":target_len,
                    "decoy_length":decoy_len,
                    **{f"tm_state_{k:02d}":f"{tm:.6f}" for k,tm in enumerate(tms)},
                    "max_target_decoy_tm":f"{max(tms):.6f}",
                    "n_candidate_domains_tried":tried,
                    "seed":args.seed,
                    "tm_cutoff":args.tm_cutoff,
                    "tm_metric":"target-normalized TM-score",
                    "foldseek_alignment_type":"",
                    "selection_backend":"USalign fallback",
                }
                break
            if found: break

        if found:
            new_rows.append(found)
            print(f"[{i}/{len(failures)}] {target_domain} -> {found['decoy_domain']}/{found['decoy_state']} maxTM={float(found['max_target_decoy_tm']):.3f} tries={tried}")
        else:
            still_failed.append(target_domain)
            print(f"[{i}/{len(failures)}] FAILED {target_domain}")

    existing_norm=[]
    for row in existing:
        row=dict(row)
        if not row.get("selection_backend"):
            row["selection_backend"]="Foldseek"
        existing_norm.append(row)

    merged=existing_norm+new_rows
    if args.out is None:
        backup=args.decoy_map.with_suffix(args.decoy_map.suffix+".before_usalign_fallback.bak")
        if not backup.exists():
            shutil.copy2(args.decoy_map,backup)
            print(f"Backup: {backup}")
        out=args.decoy_map
    else:
        out=args.out

    write_manifest(out,merged,args.n_states)

    print()
    print(f"Existing Foldseek rows: {len(existing)}")
    print(f"Added US-align fallback rows: {len(new_rows)}")
    print(f"Merged rows: {len(merged)}")
    print(f"Still failed: {len(still_failed)}")
    print(f"Output: {out}")

    rem=out.with_name(out.stem+"_still_failed.txt")
    if still_failed:
        rem.write_text("\n".join(still_failed)+"\n")
        print(f"Remaining failures: {rem}")
        sys.exit(2)
    elif rem.exists():
        rem.unlink()

if __name__=="__main__":
    main()
