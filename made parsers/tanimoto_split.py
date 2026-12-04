"""Target-independent, strict Tanimoto train/validation/test splitting.

Only RDKit is required. Positions returned by split() are zero-based row positions.
This is a dataset splitter, not a predictive sklearn Pipeline transformer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator


@dataclass
class SplitResult:
    train_indices: list[int]
    val_indices: list[int]
    test_indices: list[int]
    labels: list[str]
    cluster_ids: list[int]
    canonical_smiles: list[str]
    report: dict


class TanimotoSplitter:
    """Keep connected components of similarity >= threshold in one split.

    Repeated canonical structures stay together, including rows for different
    EGFR variants. Input must already be chemically standardized. Canonicalizing
    SMILES here does NOT remove salts, normalize tautomers or validate labels.
    """

    def __init__(self, threshold=0.7, fractions=(0.8, 0.1, 0.1),
                 radius=2, n_bits=2048, include_chirality=False,
                 random_state=67, size_tolerance=0.05):
        self.threshold = threshold
        self.fractions = fractions
        self.radius = radius
        self.n_bits = n_bits
        self.include_chirality = include_chirality
        self.random_state = random_state
        self.size_tolerance = size_tolerance

    def fit(self, X, y=None, *, fixed_test_smiles=None):
        """Build the split; y is deliberately ignored to avoid target selection."""
        if not isinstance(self.threshold, (int, float)) or not 0 < self.threshold <= 1:
            raise ValueError('threshold must be in (0, 1]')
        if (len(self.fractions) != 3 or
                any(not math.isfinite(f) or f <= 0 for f in self.fractions) or
                not math.isclose(sum(self.fractions), 1, abs_tol=1e-9)):
            raise ValueError('fractions must contain three positive values summing to 1')
        for name in ('radius', 'n_bits'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not math.isfinite(self.size_tolerance) or self.size_tolerance < 0:
            raise ValueError('size_tolerance must be finite and nonnegative')

        values = list(X)
        canonical = [self._canonical(s, i) for i, s in enumerate(values)]
        keys = sorted(set(canonical))
        if len(keys) < 3:
            raise ValueError('At least three unique molecular structures are needed')
        lookup = {s: i for i, s in enumerate(keys)}
        row_nodes = [lookup[s] for s in canonical]
        weights = [0] * len(keys)
        for i in row_nodes:
            weights[i] += 1
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits,
            includeChirality=self.include_chirality, useBondTypes=True)
        fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in keys]

        parent = list(range(len(keys)))
        sizes = [1] * len(keys)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            a, b = find(i), find(j)
            if a == b:
                return
            if sizes[a] < sizes[b]:
                a, b = b, a
            parent[b] = a
            sizes[a] += sizes[b]

        # One similarity vector at a time: no dense N x N matrix.
        edges = 0
        for i, fp in enumerate(fps):
            for j, sim in enumerate(DataStructs.BulkTanimotoSimilarity(fp, fps[:i])):
                if sim >= self.threshold:
                    union(i, j)
                    edges += 1
        components = {}
        for i in range(len(keys)):
            components.setdefault(find(i), []).append(i)
        groups = sorted(components.values(), key=lambda group: group[0])
        if len(groups) < 3:
            raise ValueError(
                f'Only {len(groups)} similarity components remain at threshold '
                f'{self.threshold}. Three nonempty splits are impossible. '
                'Inspect the component sizes or try a higher threshold.')

        pinned = set()
        if fixed_test_smiles is not None:
            fixed = {self._canonical(s, i) for i, s in enumerate(fixed_test_smiles)}
            if not fixed:
                raise ValueError('fixed_test_smiles must not be empty')
            missing = fixed - set(keys)
            if missing:
                raise ValueError(f'{len(missing)} fixed test structures are absent from X')
            for group_id, group in enumerate(groups):
                overlap = fixed.intersection(keys[i] for i in group)
                if overlap and len(overlap) != len(group):
                    raise ValueError(
                        'Fixed test boundary conflicts with the similarity threshold: '
                        'a component contains both test and non-test structures. '
                        'The fixed test was not expanded or changed.')
                if overlap:
                    pinned.add(group_id)

        rng = random.Random(self.random_state)
        order = [g for g in range(len(groups)) if g not in pinned]
        rng.shuffle(order)
        group_weights = [sum(weights[i] for i in group) for group in groups]
        order.sort(key=lambda g: group_weights[g], reverse=True)
        assignments = {g: 2 for g in pinned}
        counts = [0, 0, sum(group_weights[g] for g in pinned)]
        active = [0, 1] if fixed_test_smiles is not None else [0, 1, 2]
        if len(order) < len(active):
            raise ValueError('Not enough non-test components to create train and val')
        targets = [len(values) * f for f in self.fractions]
        if fixed_test_smiles is not None:
            remaining = len(values) - counts[2]
            denominator = self.fractions[0] + self.fractions[1]
            targets[:2] = [remaining * f / denominator for f in self.fractions[:2]]
            targets[2] = counts[2]
        for step, group_id in enumerate(order):
            empty = [k for k in active if counts[k] == 0]
            choices = empty if len(order) - step == len(empty) else list(active)
            rng.shuffle(choices)
            w = group_weights[group_id]
            # Greedy minimization of squared deviation from requested row counts.
            destination = min(choices, key=lambda k:
                              (counts[k] + w - targets[k]) ** 2 -
                              (counts[k] - targets[k]) ** 2)
            assignments[group_id] = destination
            counts[destination] += w

        names = ('train', 'val', 'test')
        node_groups = {}
        node_parts = {}
        for g, group in enumerate(groups):
            for i in group:
                node_groups[i] = g
                node_parts[i] = assignments[g]
        labels = [names[node_parts[i]] for i in row_nodes]
        cluster_ids = [node_groups[i] for i in row_nodes]
        maxima = {'train/val': None, 'train/test': None, 'val/test': None}
        for i, fp in enumerate(fps):
            for j, sim in enumerate(DataStructs.BulkTanimotoSimilarity(fp, fps[:i])):
                a, b = sorted((node_parts[i], node_parts[j]))
                if a != b:
                    key = f'{names[a]}/{names[b]}'
                    maxima[key] = sim if maxima[key] is None else max(maxima[key], sim)
                    if sim >= self.threshold:
                        raise RuntimeError('Internal error: cross-split similarity violation')
        actual = [n / len(values) for n in counts]
        deviations = [abs(n - t) / len(values) for n, t in zip(counts, targets)]
        within = max(deviations) <= self.size_tolerance
        report = {
            'rows': len(values), 'unique_structures': len(keys),
            'components': len(groups), 'similarity_edges': edges,
            'largest_component_rows': max(group_weights),
            'counts': dict(zip(names, counts)),
            'unique_structures_per_split': {
                name: sum(node_parts[i] == k for i in range(len(keys)))
                for k, name in enumerate(names)},
            'requested_fractions': dict(zip(names, self.fractions)),
            'effective_target_counts': dict(zip(names, targets)),
            'actual_fractions': dict(zip(names, actual)),
            'size_tolerance': self.size_tolerance, 'within_size_tolerance': within,
            'max_cross_split_tanimoto': maxima,
            'fixed_test': fixed_test_smiles is not None,
            'fingerprint': {'type': 'Morgan bit', 'radius': self.radius,
                            'n_bits': self.n_bits, 'include_chirality': self.include_chirality},
            'threshold': self.threshold, 'random_state': self.random_state,
            'rdkit_version': rdBase.rdkitVersion,
            'canonical_input_sha256': hashlib.sha256(
                json.dumps(canonical, ensure_ascii=False).encode()).hexdigest(),
            'component_row_sizes': sorted(group_weights, reverse=True),
        }
        if not within:
            warnings.warn('Requested split sizes were not reached within tolerance; '
                          'components were kept intact. Inspect result.report.', UserWarning)
        indices = [[i for i, label in enumerate(labels) if label == name] for name in names]
        self.result_ = SplitResult(*indices, labels, cluster_ids, canonical, report)
        return self

    def split(self, X, y=None, *, fixed_test_smiles=None):
        """Return a fresh SplitResult; this is a three-way dataset-splitting API."""
        return self.fit(X, y, fixed_test_smiles=fixed_test_smiles).result_

    @staticmethod
    def _canonical(value, position):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Missing SMILES at position {position}')
        mol = Chem.MolFromSmiles(value)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f'Invalid SMILES at position {position}: {value!r}')
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='CSV with standardized SMILES')
    parser.add_argument('output', type=Path, help='New CSV, including split and cluster IDs')
    parser.add_argument('--smiles-col', default='std_smiles')
    parser.add_argument('--threshold', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--fractions', nargs=3, type=float, default=(0.8, 0.1, 0.1))
    parser.add_argument('--fixed-test-manifest', type=Path,
                        help='Manifest from a prior run; its test structures are kept fixed')
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Output must differ from input')
    report_path = args.output.with_suffix('.report.json')
    manifest_path = args.output.with_suffix('.manifest.csv')
    if any(p.exists() for p in (args.output, report_path, manifest_path)):
        parser.error('Output files already exist; choose a new output name')
    with args.input.open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if args.smiles_col not in fields:
        parser.error(f'Missing column {args.smiles_col!r}')
    if any(c in fields for c in ('original_split', 'tanimoto_cluster', 'canonical_smiles')):
        parser.error('Input contains reserved output columns')
    fixed = None
    if args.fixed_test_manifest:
        with args.fixed_test_manifest.open(encoding='utf-8', newline='') as source:
            fixed = [r['canonical_smiles'] for r in csv.DictReader(source) if r['split'] == 'test']
    result = TanimotoSplitter(threshold=args.threshold, fractions=tuple(args.fractions),
                              random_state=args.seed).split(
                                  [r[args.smiles_col] for r in rows], fixed_test_smiles=fixed)
    output_fields = fields + (['original_split'] if 'split' in fields else ['split'])
    output_fields += ['tanimoto_cluster', 'canonical_smiles']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=output_fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            if 'split' in fields:
                row['original_split'] = row['split']
            row.update(split=result.labels[i], tanimoto_cluster=result.cluster_ids[i],
                       canonical_smiles=result.canonical_smiles[i])
            writer.writerow(row)
    with manifest_path.open('w', encoding='utf-8', newline='') as target:
        writer = csv.writer(target)
        writer.writerow(['row_position', 'canonical_smiles', 'cluster_id', 'split'])
        writer.writerows(zip(range(len(rows)), result.canonical_smiles,
                             result.cluster_ids, result.labels))
    report_path.write_text(json.dumps(result.report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result.report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
