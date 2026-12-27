"""Build the kill-matrix mutant handoff: mutmut mutants of chosen functions/files plus the DR-14 hand mutants.

Run with the conda python and PYTHONPATH holding mutmut. Only expression mutations are kept, each wrapped so that a
witness line of its own executes only after the mutated expression was evaluated (activation evidence).
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import libcst as cst
from libcst.metadata import MetadataWrapper, ParentNodeProvider, PositionProvider
from mutmut.mutation.file_mutation import _compute_mutated_function_hashes, create_mutations

# file -> (function names or None for every function, cap on kept mutants)
TARGETS = {
    "src/hhemt/processing_analysis.py": ({"_stored_slice_equals"}, 10),
    "src/hhemt/sensitivity_analysis.py": ({"_copy_series_group"}, 10),
    "src/hhemt/utils.py": ({"deferred_consolidation"}, 6),
    "src/hhemt/version_migration/runner.py": (None, 2),
    "src/hhemt/version_migration/versions/V0001__rename_scenario_dirs.py": (None, 2),
    "src/hhemt/version_migration/versions/V0017__version_provenance_stamp.py": (None, 2),
}
WITNESS = "_km_w()"
_WANT = "want_piece = want_piece.copy(data=want_piece.data.persist())"
_GOT = "got_piece = got_piece.copy(data=got_piece.data.persist())"


class _Fill(cst.CSTTransformer):
    def __init__(self, node: cst.BaseExpression):
        super().__init__()
        self.node = node

    def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.BaseExpression:
        return self.node if original_node.value == "__KM_M__" else updated_node


def _target_position(parent, node):
    """True when ``node`` is a store/delete target or a position a wrapper expression would break."""
    if isinstance(parent, (cst.AssignTarget, cst.AsName, cst.Del)):
        return True
    for attr in ("target",):
        if (
            isinstance(parent, (cst.AugAssign, cst.AnnAssign, cst.For, cst.CompFor, cst.NamedExpr))
            and getattr(parent, attr) is node
        ):
            return True
    if isinstance(parent, (cst.Annotation, cst.Decorator)):
        return True
    return False


def mutants_for(root: Path, rel: str, funcs, cap: int, covered: set[int]):
    code = (root / rel).read_text(encoding="utf-8")
    module, mutations, _, _ = create_mutations(rel, code, covered_lines=covered or None)
    wrapper = MetadataWrapper(module, unsafe_skip_copy=True)
    positions = wrapper.resolve(PositionProvider)
    parents = wrapper.resolve(ParentNodeProvider)
    kept, skipped = [], 0
    for mutation in mutations:
        outer = mutation.contained_by_top_level_function
        if not isinstance(outer, cst.FunctionDef):
            continue  # import-time code runs outside every test phase and could never be attributed
        if funcs is not None and outer.name.value not in funcs:
            continue
        if not isinstance(mutation.original_node, cst.BaseExpression) or not isinstance(
            mutation.mutated_node, cst.BaseExpression
        ):
            skipped += 1
            continue
        if _target_position(parents.get(mutation.original_node), mutation.original_node):
            skipped += 1
            continue
        kept.append(mutation)
    # Deterministic sample of at most ``cap`` mutations, spread over the function(s).
    if len(kept) > cap:
        step = len(kept) / cap
        kept = [kept[int(i * step)] for i in range(cap)]
    out = []
    for n, mutation in enumerate(kept):
        # A part of an implicitly concatenated string must stay a string literal, and libcst refuses the wrapper
        # there. Skipped here, after sampling, so the sample of a file that held no such part is unchanged.
        if isinstance(parents.get(mutation.original_node), cst.ConcatenatedString):
            skipped += 1
            continue
        slot = cst.parse_expression(f"(\n__KM_M__,\n{WITNESS},\n)[0]")
        filled = slot.visit(_Fill(mutation.mutated_node))
        assert isinstance(filled, cst.BaseExpression)  # _Fill only swaps one name for an expression
        new_module = module.deep_replace(mutation.original_node, filled)
        assert isinstance(new_module, cst.Module)  # replacing below a module keeps the module
        replacement = new_module.code + "\n\n\ndef _km_w():\n    return None\n"
        try:
            ast.parse(replacement)
        except SyntaxError:
            skipped += 1
            continue
        lines = replacement.splitlines()
        witness = [i + 1 for i, text in enumerate(lines) if text.strip() == f"{WITNESS},"]
        if len(witness) != 1:
            skipped += 1
            continue
        hashes = _compute_mutated_function_hashes(code, module, [mutation])
        out.append(
            {
                "id": f"{rel}#{n}",
                "path": rel,
                "line": positions[mutation.original_node].start.line,
                "function_hash": hashlib.sha256(json.dumps(sorted(hashes.items())).encode()).hexdigest()[:12],
                "replacement": replacement,
                "activation_line": witness[0],
            }
        )
    return out, skipped


def hand_mutants(root: Path):
    """The four wrong verifications of tests/test_review_1j3_memory_budget_review.py, as source-level mutants."""
    rel = "src/hhemt/processing_analysis.py"
    code = (root / rel).read_text(encoding="utf-8")
    assert _WANT in code and _GOT in code
    tree = ast.parse(code)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_stored_slice_equals")
    function_hash = hashlib.sha256(ast.dump(node, annotate_fields=False).encode()).hexdigest()[:12]
    want_line = code[: code.index(_WANT)].count("\n") + 1
    base = {"path": rel, "function_hash": function_hash}
    out = []
    for kind in ("previous_span", "last_span", "every_span_across_calls", "whole_slice_per_call"):
        src = code
        if kind == "previous_span":
            src = src.replace(_WANT, _WANT + "; _HELD.append(want_piece); _HELD[:] = _HELD[-4:]")
            src = src.replace(_GOT, _GOT + "; _HELD.append(got_piece); _HELD[:] = _HELD[-4:]")
        elif kind == "last_span":
            src = src.replace(_WANT, _WANT + "; _HELD[:] = [want_piece]")
            src = src.replace(_GOT, _GOT + "; _HELD.append(got_piece); _HELD[:] = _HELD[-2:]")
        elif kind == "every_span_across_calls":
            src = src.replace(_WANT, _WANT + "; _HELD.append(want_piece)").replace(
                _GOT, _GOT + "; _HELD.append(got_piece)"
            )
        else:
            marker = "        cls = TRITONSWMM_analysis_post_processing\n"
            assert src.count(marker) >= 1
            first = src.index(marker, src.index("def _stored_slice_equals"))
            src = src[:first] + "        _LOCAL = []\n" + src[first:]
            src = src.replace(_WANT, _WANT + "; _LOCAL.append(want_piece)")
            src = src.replace(_GOT, _GOT + "; _LOCAL.append(got_piece)")
        src = src + "\n\n_HELD = []\n"
        ast.parse(src)
        lines = src.splitlines()
        activation = next(
            i + 1 for i, text in enumerate(lines) if _WANT in text and ("_HELD" in text or "_LOCAL" in text)
        )
        out.append({**base, "id": f"hand:{kind}", "line": want_line, "replacement": src, "activation_line": activation})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True, help="coverage.py JSON of the unmutated selectors")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    args = parser.parse_args()
    cov = json.loads(args.coverage.read_text())["files"]
    result, stats = [], {}
    for rel, (funcs, cap) in TARGETS.items():
        entry = cov.get(rel) or cov.get(str((args.root / rel).resolve()))
        covered = set(entry["executed_lines"]) if entry else set()
        kept, skipped = mutants_for(args.root, rel, funcs, cap, covered)
        result += kept
        stats[rel] = {"covered_lines": len(covered), "kept": len(kept), "skipped_not_witnessable": skipped}
    hand = hand_mutants(args.root)
    result += hand
    stats["hand"] = [m["id"] for m in hand]
    args.out.write_text(json.dumps(result))
    args.stats.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
