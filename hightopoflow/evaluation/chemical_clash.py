
from __future__ import annotations

from collections import deque
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from Bio.PDB import PDBParser

from hightopoflow.models.autoencoder.sidechain import constants

VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
}

CONNECT_CUTOFF = 0.35

BACKBONE_BONDS = [
    ("N", "CA"),
    ("CA", "C"),
    ("C", "O"),
]

# Z-matrix parent trees cannot encode ring-closing edges.
RING_CLOSURE_BONDS = {
    "PRO": [
        ("CD", "N"),
    ],
    "PHE": [
        ("CE2", "CZ"),
    ],
    "TYR": [
        ("CE2", "CZ"),
    ],
    "HIS": [
        ("CE1", "NE2"),
    ],
    "HSD": [
        ("CE1", "NE2"),
    ],
    "HSE": [
        ("CE1", "NE2"),
    ],
    "HSP": [
        ("CE1", "NE2"),
    ],
    "TRP": [
        ("CD1", "NE1"),
        ("CE2", "CZ2"),
    ],
}

PARSER = PDBParser(QUIET=True)

def _element(atom) -> str:
    element = (atom.element or "").strip().upper()

    if element in VDW_RADII:
        return element

    # Fallback for ordinary protein atom names.
    name = atom.id.strip().upper()

    if not name:
        return ""

    if name[0] in VDW_RADII:
        return name[0]

    return ""

def _add_edge(adjacency, first, second):
    if first not in adjacency:
        return False

    if second not in adjacency:
        return False

    adjacency[first].add(second)
    adjacency[second].add(first)

    return True

def build_covalent_graph(residues):
    """
    Nodes:
        (residue_index, atom_name)

    Edges:
        backbone intra-residue
        AA_GEOMETRY parent-tree bonds
        explicit aromatic/proline ring closure bonds
        standard peptide C(i)-N(i+1)
    """

    adjacency = {}

    for ri, residue in enumerate(residues):
        for atom in residue:
            if _element(atom) == "":
                continue

            adjacency[
                (ri, atom.id.strip())
            ] = set()

    # ---------------------------------------------------------
    # Intra-residue bonds.
    # ---------------------------------------------------------
    for ri, residue in enumerate(residues):
        resname = residue.resname.upper()

        for first, second in BACKBONE_BONDS:
            _add_edge(
                adjacency,
                (ri, first),
                (ri, second),
            )

        geometry = constants.AA_GEOMETRY.get(
            resname
        )

        if geometry is not None:
            atoms = geometry["atoms"]
            parents = geometry["parents"]

            if len(atoms) != len(parents):
                raise RuntimeError(
                    f"{resname}: atoms/parents mismatch"
                )

            for atom_name, parent_triplet in zip(
                atoms,
                parents,
            ):
                direct_parent = parent_triplet[-1]

                _add_edge(
                    adjacency,
                    (ri, direct_parent),
                    (ri, atom_name),
                )

        for first, second in (
            RING_CLOSURE_BONDS.get(
                resname,
                [],
            )
        ):
            _add_edge(
                adjacency,
                (ri, first),
                (ri, second),
            )

    # ---------------------------------------------------------
    # Normal peptide bonds.
    # ---------------------------------------------------------
    for ri in range(
        len(residues) - 1
    ):
        _add_edge(
            adjacency,
            (ri, "C"),
            (ri + 1, "N"),
        )

    return adjacency

def graph_distance_leq(
    adjacency,
    start,
    target,
    maximum,
):
    """
    True iff shortest covalent-graph distance <= maximum.
    """

    if start == target:
        return True

    queue = deque(
        [(start, 0)]
    )

    visited = {
        start
    }

    while queue:
        node, depth = queue.popleft()

        if depth >= maximum:
            continue

        for neighbor in adjacency.get(
            node,
            (),
        ):
            if neighbor == target:
                return True

            if neighbor in visited:
                continue

            visited.add(
                neighbor
            )

            queue.append(
                (
                    neighbor,
                    depth + 1,
                )
            )

    return False

def chemical_clash_metrics(
    pdb_path: str | Path,
    chain_id: str,
    exclude_graph_distance: int = 3,
) -> dict[str, Any]:

    pdb_path = Path(pdb_path)

    structure = PARSER.get_structure(
        pdb_path.stem,
        str(pdb_path),
    )

    chain = next(
        chain
        for chain in structure.get_chains()
        if chain.id == chain_id
    )

    residues = [
        residue
        for residue in chain
        if residue.id[0] == " "
    ]

    adjacency = build_covalent_graph(
        residues
    )

    atoms = []

    unknown_elements = []

    for ri, residue in enumerate(residues):
        for atom in residue:
            element = _element(
                atom
            )

            if not element:
                if (
                    atom.element or ""
                ).upper() != "H":
                    unknown_elements.append(
                        (
                            ri,
                            residue.resname,
                            atom.id,
                        )
                    )
                continue

            atoms.append(
                (
                    (ri, atom.id.strip()),
                    ri,
                    residue.resname,
                    atom.id.strip(),
                    element,
                    atom,
                )
            )

    examined = 0
    clash_count = 0

    overlap_ge_0p2 = 0
    overlap_ge_0p4 = 0
    overlap_ge_0p8 = 0

    margins = []
    clearances = []

    worst = None

    adjacent_examined = 0
    nonlocal_examined = 0

    adjacent_clashes = 0
    nonlocal_clashes = 0

    for first, second in combinations(
        atoms,
        2,
    ):
        (
            node_i,
            ri,
            res_i,
            atom_i_name,
            elem_i,
            atom_i,
        ) = first

        (
            node_j,
            rj,
            res_j,
            atom_j_name,
            elem_j,
            atom_j,
        ) = second

        if graph_distance_leq(
            adjacency,
            node_i,
            node_j,
            exclude_graph_distance,
        ):
            continue

        distance = float(
            np.linalg.norm(
                np.asarray(
                    atom_i.coord,
                    dtype=float,
                )
                -
                np.asarray(
                    atom_j.coord,
                    dtype=float,
                )
            )
        )

        cutoff = (
            (
                VDW_RADII[elem_i]
                +
                VDW_RADII[elem_j]
            )
            / 2.0
            +
            CONNECT_CUTOFF
        )

        overlap = (
            cutoff
            -
            distance
        )

        clearance = (
            distance
            -
            cutoff
        )

        examined += 1

        seq_sep = abs(
            ri - rj
        )

        if seq_sep == 1:
            adjacent_examined += 1
        else:
            nonlocal_examined += 1

        margins.append(
            overlap
        )

        clearances.append(
            clearance
        )

        if overlap > 0:
            clash_count += 1

            if seq_sep == 1:
                adjacent_clashes += 1
            else:
                nonlocal_clashes += 1

        if overlap >= 0.2:
            overlap_ge_0p2 += 1

        if overlap >= 0.4:
            overlap_ge_0p4 += 1

        if overlap >= 0.8:
            overlap_ge_0p8 += 1

        if (
            worst is None
            or overlap
            >
            worst["overlap_A"]
        ):
            worst = {
                "overlap_A":
                    float(overlap),
                "distance_A":
                    float(distance),
                "cutoff_A":
                    float(cutoff),
                "seq_sep":
                    int(seq_sep),
                "res_i":
                    int(ri),
                "resname_i":
                    res_i,
                "atom_i":
                    atom_i_name,
                "res_j":
                    int(rj),
                "resname_j":
                    res_j,
                "atom_j":
                    atom_j_name,
            }

    return {
        "exclude_graph_distance":
            exclude_graph_distance,

        "atom_count":
            len(atoms),

        "unknown_element_count":
            len(unknown_elements),

        "pairs_examined":
            examined,

        "clash_count":
            clash_count,

        "clash_rate":
            (
                clash_count / examined
                if examined
                else None
            ),

        "overlap_ge_0p2_count":
            overlap_ge_0p2,

        "overlap_ge_0p4_count":
            overlap_ge_0p4,

        "overlap_ge_0p8_count":
            overlap_ge_0p8,

        "max_overlap_A":
            (
                max(margins)
                if margins
                else None
            ),

        "min_clearance_A":
            (
                min(clearances)
                if clearances
                else None
            ),

        "adjacent_pairs_examined":
            adjacent_examined,

        "nonlocal_pairs_examined":
            nonlocal_examined,

        "adjacent_clash_count":
            adjacent_clashes,

        "nonlocal_clash_count":
            nonlocal_clashes,

        "worst_pair":
            worst,

        "unknown_elements":
            unknown_elements,
    }

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "pdb",
    )

    parser.add_argument(
        "chain",
    )

    parser.add_argument(
        "--exclude-graph-distance",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    result = chemical_clash_metrics(
        args.pdb,
        args.chain,
        args.exclude_graph_distance,
    )

    print(
        json.dumps(
            result,
            indent=2,
        )
    )
