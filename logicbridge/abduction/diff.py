"""Active-clause diff between the two saturated refutations.

    active_Q    : clauses active when KB ∪ CNF(¬Q) saturated
    active_notQ : clauses active when KB ∪ CNF(Q)  saturated
    diff_Q      : active_Q − active_notQ   (goals for abduction)
    intersection: active_Q ∩ active_notQ   (backbone: derivable in both
                                            cases, hence entailed by KB)
"""

from ..logic.clause import Const, unify_predicates

MAX_KB_SIZE = 500


def extract_active_clauses(trace):
    for entry in reversed(trace):
        if entry.rule in ("no_progress", "max_clause_limit"):
            return set(entry.details["active_clauses"])
    raise ValueError("No saturation entry found (refutation succeeded?)")


def has_const(clause):
    return any(isinstance(arg, Const)
               for pred in clause.predicate_set for arg in pred.args)


def can_resolve_with_constants(s1, s2):
    for p1 in s1.predicate_set:
        if any(isinstance(arg, Const) for arg in p1.args):
            for p2 in s2.predicate_set:
                if p1.name == p2.name and p1.negative != p2.negative:
                    if unify_predicates(p1, p2) is not False:
                        return True
    return False


def inner_resolution(KB, KB_HASH):
    """Close KB under resolutions on constant-bearing literals (bounded by
    MAX_KB_SIZE)."""
    while True:
        history = {}
        new_set = set()
        # fixed order: with the size cap, set order (which depends on
        # PYTHONHASHSEED) would change which clauses are derived
        for s1 in sorted(KB, key=str):
            if not has_const(s1):
                continue
            for s2 in sorted(s1.get_resolving_clauses(KB_HASH), key=str):
                if s1 is s2 or not can_resolve_with_constants(s1, s2):
                    continue
                key1, key2 = str(s1), str(s2)
                if key2 in history and key1 in history[key2]:
                    continue
                if key1 in history and key2 in history[key1]:
                    continue
                history.setdefault(key1, set()).add(key2)
                for r in s1.resolve(s2):
                    new_set.add(r)
        if new_set.issubset(KB):
            break
        new_set -= KB
        if len(KB) + len(new_set) > MAX_KB_SIZE:
            break
        # new clauses join KB but not KB_HASH: they resolve against the
        # original clauses only
        KB |= new_set


def active_clause_diff(trace_Q, trace_notQ):
    KB_Q, KB_notQ = set(), set()
    KB_HASH_Q, KB_HASH_notQ = {}, {}
    for cl in extract_active_clauses(trace_Q):
        cl.add_statement_to_KB(KB_Q, KB_HASH_Q)
    for cl in extract_active_clauses(trace_notQ):
        cl.add_statement_to_KB(KB_notQ, KB_HASH_notQ)

    inner_resolution(KB_Q, KB_HASH_Q)
    inner_resolution(KB_notQ, KB_HASH_notQ)

    KB_Q = set(str(s) for s in KB_Q)
    KB_notQ = set(str(s) for s in KB_notQ)
    return {
        "active_Q": KB_Q,
        "active_notQ": KB_notQ,
        "diff_Q": KB_Q - KB_notQ,
        "diff_notQ": KB_notQ - KB_Q,
        "intersection": KB_Q & KB_notQ,
    }
