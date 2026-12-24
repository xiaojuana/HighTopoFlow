"""Matched topology and KL metrics. Experiment manifests and configurations are supplied externally."""
from __future__ import annotations

from collections import defaultdict

from hightopoflow.evaluation.distributions import AA_ORDER, count_generated_distributions, count_reference_distributions, distance, get_chain_from_pdb, get_sequence_from_residues, kl_divergence, standard_residues

class ProtocolError(RuntimeError):
    pass

def residues_and_sequence(row: dict):
    pdb_path = str(row["raw_pdb"])
    lig_chain = str(row["ligand_chain"])
    chain = get_chain_from_pdb(pdb_path, lig_chain)
    residues = standard_residues(chain)

    if not residues:
        raise ProtocolError(
            f"no standard ligand residues in {pdb_path}, chain {lig_chain}"
        )

    pdb_seq = get_sequence_from_residues(residues)
    gen_seq = str(row.get("generated_sequence") or pdb_seq)

    if len(gen_seq) != len(residues):
        raise ProtocolError(
            f"sequence/PDB residue-count mismatch for "
            f"{row['target_id']}/seed{row['generation_seed']}: "
            f"{len(gen_seq)} != {len(residues)}"
        )

    return residues, gen_seq

def matched_success(row: dict, condition: str) -> bool:
    residues, peptide = residues_and_sequence(row)
    n = len(residues)

    if condition == "C1":
        for i in range(n):
            if peptide[i] != "K":
                continue

            j = i + 3
            if j < n and peptide[j] in {"D", "E"}:
                d = distance(residues[i], "C", residues[j], "C")
                if d is not None and 4.0 < d < 6.5:
                    return True

            j = i + 4
            if j < n and peptide[j] in {"D", "E"}:
                d = distance(residues[i], "C", residues[j], "C")
                if d is not None and 4.0 < d < 6.5:
                    return True

        return False

    if condition == "C2":
        d = distance(residues[0], "C", residues[-1], "C")
        return d is not None and d < 5.0

    if condition == "C3":
        for i in range(n):
            if peptide[i] != "C":
                continue
            for j in range(i + 1, n):
                if peptide[j] != "C":
                    continue
                d = distance(residues[i], "C", residues[j], "C")
                if d is not None and d < 6.0:
                    return True
        return False

    if condition == "C4":
        cys = [i for i, aa in enumerate(peptide) if aa == "C"]

        for a in range(len(cys)):
            for b in range(a + 1, len(cys)):
                for c in range(b + 1, len(cys)):
                    i, j, k = cys[a], cys[b], cys[c]

                    ds = (
                        distance(residues[i], "C", residues[j], "C"),
                        distance(residues[j], "C", residues[k], "C"),
                        distance(residues[k], "C", residues[i], "C"),
                    )

                    if all(d is not None and d < 10.0 for d in ds):
                        return True

        return False

    raise ProtocolError(f"unsupported condition: {condition}")

def aa_counts_without_excluded(counts, excluded: set[str]):
    if not excluded:
        return list(counts)

    return [
        count
        for aa, count in zip(AA_ORDER, counts)
        if aa not in excluded
    ]

def calculate_kl(rows: list[dict], args, condition: str) -> dict:
    for path in (
        args.train_index,
        args.train_pdb_root,
        args.test_index,
        args.test_pdb_root,
    ):
        if not path.exists():
            raise FileNotFoundError(f"KL reference input missing: {path}")

    items = [
        {
            "id": row["target_id"],
            "number": row["candidate_index"],
            "gen_pdb": row["raw_pdb"],
            "gen_seq": row["generated_sequence"],
            "lig_chain": row["ligand_chain"],
            "rec_chain": row["receptor_chain"],
        }
        for row in rows
    ]

    reference = count_reference_distributions(
        [str(args.train_index), str(args.test_index)],
        [str(args.train_pdb_root), str(args.test_pdb_root)],
        min_length=0,
        sidechain_mode="internal_coord",
        workers=args.reference_workers,
    )

    generated = count_generated_distributions(
        items,
        str(args.generation_results),
        min_length=0,
        sidechain_mode="internal_coord",
        workers=args.generated_workers,
    )

    excluded = {"C1": {"K", "D", "E"}, "C2": set(), "C3": {"C"}, "C4": {"C"}}[condition]

    ref_aa = aa_counts_without_excluded(reference["aa"], excluded)
    gen_aa = aa_counts_without_excluded(generated["aa"], excluded)

    return {
        "AA-KL": float(kl_divergence(ref_aa, gen_aa)),
        "B-KL": float(
            kl_divergence(reference["backbone"], generated["backbone"])
        ),
        "S-KL": float(
            kl_divergence(reference["sidechain"], generated["sidechain"])
        ),
        "aa_kl_excluded_aas": sorted(excluded),
        "sidechain_mode": "internal_coord",
        "min_length": 0,
        "helper":
            "evaluate_utils.cp_eval_common "
            "count_reference_distributions/"
            "count_generated_distributions/kl_divergence",
    }

def evaluate(rows: list[dict], target_ids: list[str], condition: str, *, first_seed: int):
    evaluated = []
    grouped = defaultdict(list)

    for row in rows:
        success = bool(matched_success(row, condition))

        record = {
            "target_id": row["target_id"],
            "target_order": int(row["target_order"]),
            "candidate_index": int(row["candidate_index"]),
            "generation_seed": int(row["generation_seed"]),
            "success": success,
            "raw_pdb": row["raw_pdb"],
        }

        evaluated.append(record)
        grouped[row["target_id"]].append(record)

    pass5_count = sum(
        any(r["success"] for r in grouped[target_id])
        for target_id in target_ids
    )

    pass1_count = sum(
        next(
            r["success"]
            for r in grouped[target_id]
            if r["generation_seed"] == first_seed
        )
        for target_id in target_ids
    )

    sample_success_count = sum(r["success"] for r in evaluated)

    n_targets = len(target_ids)
    n_samples = len(evaluated)

    return evaluated, {
        "Pass@5": pass5_count / n_targets,
        "Pass@5_percent": 100.0 * pass5_count / n_targets,
        "Pass@5_numerator": pass5_count,
        "Pass@5_denominator": n_targets,

        "Pass@1": pass1_count / n_targets,
        "Pass@1_percent": 100.0 * pass1_count / n_targets,
        "Pass@1_numerator": pass1_count,
        "Pass@1_denominator": n_targets,

        "sample_success": sample_success_count / n_samples,
        "sample_success_percent":
            100.0 * sample_success_count / n_samples,
        "sample_success_numerator": sample_success_count,
        "sample_success_denominator": n_samples,
    }
