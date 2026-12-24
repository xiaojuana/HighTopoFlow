# -*- coding:utf-8 -*-
import json
import math
import os
import warnings
from collections import defaultdict
from multiprocessing import Pool
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from Bio import PDB
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import PPBuilder, is_aa
from Bio.PDB.vectors import calc_dihedral
from Bio.SeqUtils import seq1

warnings.filterwarnings(
    "ignore",
    message="'where' used without 'out'.*",
    category=UserWarning,
    module="Bio.PDB.vectors",
)

# Preserve the amino-acid order used by AA-KL_util.ipynb (Q precedes E).
AA_ORDER = list("ARNDCQEGHILKMFPSTWYV")
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ORDER)}
CHI_ATOMS = {
    "ARG": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "NE"),
        ("CG", "CD", "NE", "CZ"),
    ],
    "ASN": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "OD1"),
    ],
    "ASP": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "OD1"),
    ],
    "CYS": [
        ("N", "CA", "CB", "SG"),
    ],
    "GLN": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "OE1"),
    ],
    "GLU": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "OE1"),
    ],
    "HIS": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "ND1"),
    ],
    "ILE": [
        ("N", "CA", "CB", "CG1"),
        ("CA", "CB", "CG1", "CD1"),
    ],
    "LEU": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ],
    "LYS": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
        ("CB", "CG", "CD", "CE"),
        ("CG", "CD", "CE", "NZ"),
    ],
    "MET": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "SD"),
        ("CB", "CG", "SD", "CE"),
    ],
    "PHE": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ],
    "PRO": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD"),
    ],
    "SER": [
        ("N", "CA", "CB", "OG"),
    ],
    "THR": [
        ("N", "CA", "CB", "OG1"),
    ],
    "TRP": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ],
    "TYR": [
        ("N", "CA", "CB", "CG"),
        ("CA", "CB", "CG", "CD1"),
    ],
    "VAL": [
        ("N", "CA", "CB", "CG1"),
    ],
}

def load_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def read_target_ids(path: str) -> List[str]:
    ids = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ids.append(line.split()[0])
    return ids

def filter_items(
    items: Sequence[dict],
    target_ids: Optional[Sequence[str]] = None,
    max_samples_per_target: Optional[int] = None,
) -> List[dict]:
    target_set = set(target_ids) if target_ids is not None else None
    counts = defaultdict(int)
    selected = []
    for item in items:
        item_id = item["id"]
        if target_set is not None and item_id not in target_set:
            continue
        if max_samples_per_target is not None and counts[item_id] >= max_samples_per_target:
            continue
        selected.append(item)
        counts[item_id] += 1
    return selected

def resolve_result_pdb(path: str, results_path: str) -> str:
    if os.path.exists(path):
        return path
    root = os.path.dirname(results_path)
    candidate = os.path.join(root, path)
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.normpath(os.path.join(root, "..", path))
    if os.path.exists(candidate):
        return candidate
    return path

def read_dataset_index(index_path: str, required_label: Optional[str] = "0") -> List[Tuple[str, str, str]]:
    entries = []
    with open(index_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            if required_label is not None and len(parts) >= 4 and parts[3] != str(required_label):
                continue
            entries.append((parts[0], parts[1], parts[2]))
    return entries

def get_chain_from_pdb(pdb_path: str, chain_id: str):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("peptide", pdb_path)
    return structure[0][chain_id]

def get_structure_and_chain_from_pdb(pdb_path: str, chain_id: str):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("peptide", pdb_path)
    return structure, structure[0][chain_id]

def standard_residues(chain) -> List:
    return [res for res in chain.get_residues() if is_aa(res, standard=True)]

def get_ligand_residues_from_result(item: dict, results_path: str) -> List:
    pdb_path = resolve_result_pdb(item["gen_pdb"], results_path)
    chain = get_chain_from_pdb(pdb_path, item["lig_chain"])
    return standard_residues(chain)

def get_sequence_from_residues(residues: Sequence) -> str:
    seq = []
    for res in residues:
        try:
            seq.append(seq1(res.get_resname()))
        except Exception:
            continue
    return "".join(seq)

def distance(res_a, atom_a: str, res_b, atom_b: str) -> Optional[float]:
    if atom_a not in res_a or atom_b not in res_b:
        return None
    return float(np.linalg.norm(res_a[atom_a].coord - res_b[atom_b].coord))

def group_by_id(items: Iterable[dict]) -> Dict[str, List[dict]]:
    grouped = defaultdict(list)
    for item in items:
        grouped[item["id"]].append(item)
    return grouped

def degrees(rad_angle):
    if rad_angle is None:
        return None
    angle = float(rad_angle) * 180.0 / math.pi
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle + 180

def bin_angle(angle: Optional[float], bins: int = 36) -> Optional[int]:
    if angle is None or np.isnan(angle):
        return None
    idx = int(angle // (360 / bins))
    if 0 <= idx < bins:
        return idx
    if idx == bins:
        return bins - 1
    return None

def kl_divergence(reference_counts: Sequence[float], generated_counts: Sequence[float], epsilon: float = 1e-10) -> float:
    p = np.asarray(reference_counts, dtype=float)
    q = np.asarray(generated_counts, dtype=float)
    p = p / p.sum()
    q = q / q.sum()
    # Match the released notebooks: smoothing is applied after normalization.
    p = p + epsilon
    q = q + epsilon
    return float(np.sum(p * np.log(p / q)))

def count_reference_amino_acids(index_paths: Sequence[str], pdb_roots: Sequence[str], min_length: int) -> List[int]:
    counts = [0] * len(AA_ORDER)
    for index_path, pdb_root in zip(index_paths, pdb_roots):
        for pdb_id, _, peptide_chain in read_dataset_index(index_path):
            pdb_path = os.path.join(pdb_root, f"{pdb_id}.pdb")
            if not os.path.exists(pdb_path):
                continue
            try:
                residues = standard_residues(get_chain_from_pdb(pdb_path, peptide_chain))
            except Exception:
                continue
            if len(residues) < min_length:
                continue
            for aa in get_sequence_from_residues(residues):
                if aa in AA_TO_INDEX:
                    counts[AA_TO_INDEX[aa]] += 1
    return counts

def count_generated_amino_acids(items: Sequence[dict], min_length: int) -> List[int]:
    counts = [0] * len(AA_ORDER)
    for item in items:
        seq = item.get("gen_seq", "")
        if len(seq) < min_length:
            continue
        for aa in seq:
            if aa in AA_TO_INDEX:
                counts[AA_TO_INDEX[aa]] += 1
    return counts

def _generated_distribution_counts(task):
    item, results_path, min_length, sidechain_mode = task
    aa_counts = [0] * len(AA_ORDER)
    backbone_counts = [0] * 72
    sidechain_counts = {f"chi{i}": [0] * 36 for i in range(1, 5)}
    sequence = item.get("gen_seq", "")
    if len(sequence) < min_length:
        return aa_counts, backbone_counts, flatten_chi_counts(sidechain_counts)

    for aa in sequence:
        if aa in AA_TO_INDEX:
            aa_counts[AA_TO_INDEX[aa]] += 1
    try:
        pdb_path = resolve_result_pdb(item["gen_pdb"], results_path)
        structure, chain = get_structure_and_chain_from_pdb(pdb_path, item["lig_chain"])
    except Exception:
        return aa_counts, backbone_counts, flatten_chi_counts(sidechain_counts)

    ppb = PPBuilder()
    for poly in ppb.build_peptides(chain):
        for phi, psi in poly.get_phi_psi_list():
            if phi is None or psi is None:
                continue
            phi_idx = bin_angle(degrees(phi))
            psi_idx = bin_angle(degrees(psi))
            if phi_idx is not None and psi_idx is not None:
                backbone_counts[phi_idx] += 1
                backbone_counts[36 + psi_idx] += 1

    if sidechain_mode == "internal_coord":
        try:
            structure.atom_to_internal_coordinates()
        except Exception:
            return aa_counts, backbone_counts, flatten_chi_counts(sidechain_counts)
        for residue in chain.get_residues():
            _add_residue_internal_chi_counts(residue, sidechain_counts)
    else:
        for residue in chain.get_residues():
            _add_residue_chi_counts(residue, sidechain_counts)
    return aa_counts, backbone_counts, flatten_chi_counts(sidechain_counts)

def count_generated_distributions(
    items: Sequence[dict],
    results_path: str,
    min_length: int,
    sidechain_mode: str = "internal_coord",
    workers: int = 1,
) -> Dict[str, List[int]]:
    tasks = [(item, results_path, min_length, sidechain_mode) for item in items]
    totals = {
        "aa": np.zeros(len(AA_ORDER), dtype=np.int64),
        "backbone": np.zeros(72, dtype=np.int64),
        "sidechain": np.zeros(144, dtype=np.int64),
    }
    if workers > 1:
        with Pool(processes=workers) as pool:
            results = pool.imap_unordered(_generated_distribution_counts, tasks, chunksize=16)
            for aa, backbone, sidechain in results:
                totals["aa"] += aa
                totals["backbone"] += backbone
                totals["sidechain"] += sidechain
    else:
        for task in tasks:
            aa, backbone, sidechain = _generated_distribution_counts(task)
            totals["aa"] += aa
            totals["backbone"] += backbone
            totals["sidechain"] += sidechain
    return {key: values.tolist() for key, values in totals.items()}

def _reference_distribution_counts(task):
    pdb_path, peptide_chain, min_length, sidechain_min_length, sidechain_mode = task
    aa_counts = [0] * len(AA_ORDER)
    backbone_counts = [0] * 72
    sidechain_counts = {f"chi{i}": [0] * 36 for i in range(1, 5)}
    try:
        structure, chain = get_structure_and_chain_from_pdb(pdb_path, peptide_chain)
        residues = list(chain.get_residues())
    except Exception:
        return aa_counts, backbone_counts, flatten_chi_counts(sidechain_counts)

    if len(residues) >= min_length:
        for residue in residues:
            aa = seq1(residue.get_resname(), custom_map={"UNK": ""})
            if aa in AA_TO_INDEX:
                aa_counts[AA_TO_INDEX[aa]] += 1

        ppb = PPBuilder()
        for poly in ppb.build_peptides(chain):
            for phi, psi in poly.get_phi_psi_list():
                if phi is None or psi is None:
                    continue
                phi_idx = bin_angle(degrees(phi))
                psi_idx = bin_angle(degrees(psi))
                if phi_idx is not None and psi_idx is not None:
                    backbone_counts[phi_idx] += 1
                    backbone_counts[36 + psi_idx] += 1

    if len(residues) >= sidechain_min_length:
        if sidechain_mode == "internal_coord":
            try:
                structure.atom_to_internal_coordinates()
            except Exception:
                return aa_counts, backbone_counts, flatten_chi_counts(sidechain_counts)
            for residue in chain.get_residues():
                _add_residue_internal_chi_counts(residue, sidechain_counts)
        else:
            for residue in residues:
                _add_residue_chi_counts(residue, sidechain_counts)

    return aa_counts, backbone_counts, flatten_chi_counts(sidechain_counts)

def count_reference_distributions(
    index_paths: Sequence[str],
    pdb_roots: Sequence[str],
    min_length: int,
    sidechain_min_length: Optional[int] = None,
    sidechain_mode: str = "internal_coord",
    workers: int = 1,
) -> Dict[str, List[int]]:
    sidechain_min_length = min_length if sidechain_min_length is None else sidechain_min_length
    tasks = []
    for index_path, pdb_root in zip(index_paths, pdb_roots):
        for pdb_id, _, peptide_chain in read_dataset_index(index_path):
            pdb_path = os.path.join(pdb_root, f"{pdb_id}.pdb")
            if os.path.exists(pdb_path):
                tasks.append((pdb_path, peptide_chain, min_length, sidechain_min_length, sidechain_mode))

    totals = {
        "aa": np.zeros(len(AA_ORDER), dtype=np.int64),
        "backbone": np.zeros(72, dtype=np.int64),
        "sidechain": np.zeros(144, dtype=np.int64),
    }
    if workers > 1:
        with Pool(processes=workers) as pool:
            results = pool.imap_unordered(_reference_distribution_counts, tasks, chunksize=16)
            for aa, backbone, sidechain in results:
                totals["aa"] += aa
                totals["backbone"] += backbone
                totals["sidechain"] += sidechain
    else:
        for task in tasks:
            aa, backbone, sidechain = _reference_distribution_counts(task)
            totals["aa"] += aa
            totals["backbone"] += backbone
            totals["sidechain"] += sidechain
    return {key: values.tolist() for key, values in totals.items()}

def count_reference_backbone_angles(index_paths: Sequence[str], pdb_roots: Sequence[str], min_length: int) -> List[int]:
    counts = [0] * 72
    ppb = PPBuilder()
    for index_path, pdb_root in zip(index_paths, pdb_roots):
        for pdb_id, _, peptide_chain in read_dataset_index(index_path):
            pdb_path = os.path.join(pdb_root, f"{pdb_id}.pdb")
            if not os.path.exists(pdb_path):
                continue
            try:
                residues = standard_residues(get_chain_from_pdb(pdb_path, peptide_chain))
                chain = get_chain_from_pdb(pdb_path, peptide_chain)
            except Exception:
                continue
            if len(residues) < min_length:
                continue
            for poly in ppb.build_peptides(chain):
                for phi, psi in poly.get_phi_psi_list():
                    if phi is None or psi is None:
                        continue
                    phi_idx = bin_angle(degrees(phi))
                    psi_idx = bin_angle(degrees(psi))
                    if phi_idx is not None and psi_idx is not None:
                        counts[phi_idx] += 1
                        counts[36 + psi_idx] += 1
    return counts

def count_generated_backbone_angles(items: Sequence[dict], results_path: str, min_length: int) -> List[int]:
    counts = [0] * 72
    ppb = PPBuilder()
    for item in items:
        if len(item.get("gen_seq", "")) < min_length:
            continue
        try:
            pdb_path = resolve_result_pdb(item["gen_pdb"], results_path)
            chain = get_chain_from_pdb(pdb_path, item["lig_chain"])
        except Exception:
            continue
        for poly in ppb.build_peptides(chain):
            for phi, psi in poly.get_phi_psi_list():
                if phi is None or psi is None:
                    continue
                phi_idx = bin_angle(degrees(phi))
                psi_idx = bin_angle(degrees(psi))
                if phi_idx is not None and psi_idx is not None:
                    counts[phi_idx] += 1
                    counts[36 + psi_idx] += 1
    return counts

def _add_residue_chi_counts(residue, counts: Dict[str, List[int]]):
    if not is_aa(residue, standard=True):
        return
    chi_defs = CHI_ATOMS.get(residue.get_resname(), [])
    for chi_idx, atom_names in enumerate(chi_defs[:4], start=1):
        if any(atom_name not in residue for atom_name in atom_names):
            continue
        try:
            vectors = [residue[atom_name].get_vector() for atom_name in atom_names]
            angle = calc_dihedral(*vectors)
        except Exception:
            continue
        bin_idx = bin_angle(degrees(angle))
        if bin_idx is not None:
            counts[f"chi{chi_idx}"][bin_idx] += 1

def _add_residue_internal_chi_counts(residue, counts: Dict[str, List[int]]):
    res_name = residue.resname
    if res_name not in PDB.Polypeptide.standard_aa_names:
        return
    ic = getattr(residue, "internal_coord", None)
    if ic is None:
        return
    for chi_idx in range(1, 5):
        chi_name = f"chi{chi_idx}"
        try:
            chi_angle = ic.get_angle(chi_name)
        except (KeyError, AttributeError):
            continue
        if chi_angle is None:
            continue
        chi_deg = degrees(chi_angle)
        bin_idx = bin_angle(chi_deg)
        if bin_idx is not None:
            counts[chi_name][bin_idx] += 1

def flatten_chi_counts(counts: Dict[str, List[int]]) -> List[int]:
    flat = []
    for chi_idx in range(1, 5):
        flat.extend(counts[f"chi{chi_idx}"])
    return flat

def count_reference_sidechain_angles(index_paths: Sequence[str], pdb_roots: Sequence[str], min_length: int) -> List[int]:
    counts = {f"chi{i}": [0] * 36 for i in range(1, 5)}
    for index_path, pdb_root in zip(index_paths, pdb_roots):
        for pdb_id, _, peptide_chain in read_dataset_index(index_path):
            pdb_path = os.path.join(pdb_root, f"{pdb_id}.pdb")
            if not os.path.exists(pdb_path):
                continue
            try:
                residues = standard_residues(get_chain_from_pdb(pdb_path, peptide_chain))
            except Exception:
                continue
            if len(residues) < min_length:
                continue
            for residue in residues:
                _add_residue_chi_counts(residue, counts)
    return flatten_chi_counts(counts)

def count_reference_sidechain_angles_internal_coord(
    index_paths: Sequence[str],
    pdb_roots: Sequence[str],
    min_length: int,
) -> List[int]:
    counts = {f"chi{i}": [0] * 36 for i in range(1, 5)}
    for index_path, pdb_root in zip(index_paths, pdb_roots):
        for pdb_id, _, peptide_chain in read_dataset_index(index_path):
            pdb_path = os.path.join(pdb_root, f"{pdb_id}.pdb")
            if not os.path.exists(pdb_path):
                continue
            try:
                structure, chain = get_structure_and_chain_from_pdb(pdb_path, peptide_chain)
                residues = list(chain.get_residues())
                if len(residues) < min_length:
                    continue
                structure.atom_to_internal_coordinates()
            except Exception:
                continue
            for residue in chain.get_residues():
                _add_residue_internal_chi_counts(residue, counts)
    return flatten_chi_counts(counts)

def count_generated_sidechain_angles(items: Sequence[dict], results_path: str, min_length: int) -> List[int]:
    counts = {f"chi{i}": [0] * 36 for i in range(1, 5)}
    for item in items:
        if len(item.get("gen_seq", "")) < min_length:
            continue
        try:
            residues = get_ligand_residues_from_result(item, results_path)
        except Exception:
            continue
        for residue in residues:
                _add_residue_chi_counts(residue, counts)
    return flatten_chi_counts(counts)

def count_generated_sidechain_angles_internal_coord(
    items: Sequence[dict],
    results_path: str,
    min_length: int,
) -> List[int]:
    counts = {f"chi{i}": [0] * 36 for i in range(1, 5)}
    for item in items:
        if len(item.get("gen_seq", "")) < min_length:
            continue
        try:
            pdb_path = resolve_result_pdb(item["gen_pdb"], results_path)
            structure, chain = get_structure_and_chain_from_pdb(pdb_path, item["lig_chain"])
            structure.atom_to_internal_coordinates()
        except Exception:
            continue
        for residue in chain.get_residues():
            _add_residue_internal_chi_counts(residue, counts)
    return flatten_chi_counts(counts)

def source_success(item: dict, results_path: str, condition: int) -> bool:
    residues = get_ligand_residues_from_result(item, results_path)
    peptide = item.get("gen_seq") or get_sequence_from_residues(residues)
    if condition == 1:
        if len(peptide) < 5:
            return False
        for i in range(0, len(residues) - 4):
            d3 = distance(residues[i], "C", residues[i + 3], "C")
            d4 = distance(residues[i], "C", residues[i + 4], "C")
            if peptide[i] == "K":
                if peptide[i + 3] in "DE" and d3 is not None and 4 < d3 < 6.5:
                    return True
                if peptide[i + 4] in "DE" and d4 is not None and 4 < d4 < 6.5:
                    return True
        return False
    if condition == 2:
        if not residues:
            return False
        d = distance(residues[0], "C", residues[-1], "C")
        return d is not None and d < 5
    if condition == 3:
        if len(peptide) < 4:
            return False
        for i in range(len(residues)):
            for j in range(i + 1, len(residues)):
                d = distance(residues[i], "C", residues[j], "C")
                if peptide[i] == "C" and peptide[j] == "C" and d is not None and d < 6:
                    return True
        return False
    if condition == 4:
        if len(peptide) < 13 or peptide.count("C") not in [3, 4]:
            return False
        for i in range(len(residues)):
            for j in range(i + 1, len(residues)):
                for k in range(j + 1, len(residues)):
                    if not (peptide[i] == peptide[j] == peptide[k] == "C"):
                        continue
                    d1 = distance(residues[i], "C", residues[j], "C")
                    d2 = distance(residues[j], "C", residues[k], "C")
                    d3 = distance(residues[k], "C", residues[i], "C")
                    if all(d is not None and 6 < d < 10 for d in [d1, d2, d3]):
                        return True
        return False
    raise ValueError(f"Unsupported condition: {condition}")

def paper_success(
    item: dict,
    results_path: str,
    condition: int,
    head_tail_threshold: float,
    disulfide_threshold: float,
    stapled_min: float,
    stapled_max: float,
    bicycle_min: float,
    bicycle_max: float,
) -> bool:
    residues = get_ligand_residues_from_result(item, results_path)
    peptide = item.get("gen_seq") or get_sequence_from_residues(residues)
    if condition == 1:
        for i in range(0, max(0, len(residues) - 4)):
            if peptide[i] != "K":
                continue
            d3 = distance(residues[i], "C", residues[i + 3], "C")
            d4 = distance(residues[i], "C", residues[i + 4], "C")
            if peptide[i + 3] in {"D", "E"} and d3 is not None and stapled_min < d3 < stapled_max:
                return True
            if peptide[i + 4] in {"D", "E"} and d4 is not None and stapled_min < d4 < stapled_max:
                return True
        return False
    if condition == 2:
        if not residues:
            return False
        d = distance(residues[0], "C", residues[-1], "C")
        return d is not None and d < head_tail_threshold
    if condition == 3:
        for i in range(len(residues)):
            for j in range(i + 1, len(residues)):
                d = distance(residues[i], "C", residues[j], "C")
                if peptide[i] == "C" and peptide[j] == "C" and d is not None and d < disulfide_threshold:
                    return True
        return False
    if condition == 4:
        for i in range(len(residues)):
            for j in range(i + 1, len(residues)):
                for k in range(j + 1, len(residues)):
                    if not (peptide[i] == peptide[j] == peptide[k] == "C"):
                        continue
                    ds = [
                        distance(residues[i], "C", residues[j], "C"),
                        distance(residues[j], "C", residues[k], "C"),
                        distance(residues[k], "C", residues[i], "C"),
                    ]
                    if all(d is not None and bicycle_min < d < bicycle_max for d in ds):
                        return True
        return False
    raise ValueError(f"Unsupported condition: {condition}")

def success_summary(items: Sequence[dict], results_path: str, condition: int, success_fn) -> Tuple[float, int, int, int]:
    grouped = group_by_id(items)
    successful_ids = 0
    successful_samples = 0
    for group in grouped.values():
        group_has_success = False
        for item in group:
            try:
                ok = success_fn(item, results_path, condition)
            except Exception:
                ok = False
            if ok:
                successful_samples += 1
                group_has_success = True
        if group_has_success:
            successful_ids += 1
    total_ids = len(grouped)
    return successful_ids / total_ids if total_ids else 0.0, successful_ids, total_ids, successful_samples

def write_report(path: str, report: dict):
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
