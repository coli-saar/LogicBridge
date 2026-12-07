"""One consistency check of the abduced premises that the proof uses.

After abduction succeeds, the search prunes H to the rules the closed gap
clause depends on (search.proof_rules). This module runs the resolution
prover once on P ∪ H_proof, where P are the premise clauses (no Q, no ¬Q), with
the clauses of H_proof as the set of support:

    "inconsistent" : ⊥ derived, P ∪ H_proof is unsatisfiable (sound verdict)
    "consistent"   : saturated without ⊥ (no inconsistency found; the prover
                     is sound but not complete, see logic/clause.py)
    "unknown"      : clause budget hit before saturation
    "error: ..."   : the check itself failed (never fails the example)

The result is reported only; it does not change the prediction.

Rules are turned into clauses from the search's internal literal strings, so
Skolem terms (sk1, sk_obs_*) keep their identity; re-parsing the readable FOL
would rename them.
"""

from itertools import product

from ..logic.clause import Predicate, Statement
from ..logic.formula import Var, Const, Func
from ..logic.resolution import FOL_Resolution


# ---------------------------------------------------------------- string -> clause
def _skip(s, i):
    while i < len(s) and s[i] == " ":
        i += 1
    return i


def _parse_term(s, i=0):
    """One term in str() form, Var(x) / Const(a) / Func(f, [t, ...]), starting
    at s[i]; returns (term, next index)."""
    i = _skip(s, i)
    for kind in ("Var(", "Const(", "Func("):
        if s.startswith(kind, i):
            i += len(kind)
            break
    else:
        raise ValueError(f"cannot parse term at {s[i:]!r}")
    if kind != "Func(":
        j = s.index(")", i)
        name = s[i:j].strip()
        return (Var(name) if kind == "Var(" else Const(name)), j + 1
    j = s.index(",", i)
    name = s[i:j].strip()
    i = s.index("[", j) + 1
    args = []
    while True:
        i = _skip(s, i)
        if s[i] == "]":
            i += 1
            break
        t, i = _parse_term(s, i)
        args.append(t)
        i = _skip(s, i)
        if s[i] == ",":
            i += 1
    i = _skip(s, i)
    if s[i] != ")":
        raise ValueError(f"expected ')' at {s[i:]!r}")
    return Func(name, args), i + 1


def parse_literal(lit):
    """'~p(Const(a),Func(sk1, [Var(x)]))' -> Predicate."""
    lit = lit.strip()
    negative = lit.startswith("~")
    if negative:
        lit = lit[1:]
    k = lit.index("(")
    name, body = lit[:k], lit[k + 1:-1]
    args, i = [], 0
    while i < len(body):
        t, i = _parse_term(body, i)
        args.append(t)
        while i < len(body) and body[i] in ", ":
            i += 1
    return Predicate(name, args, negative=negative)


def _rename(term, tag):
    """Rename variables apart (the prover does not), so a rule's variables
    cannot clash with those of P or of other rules."""
    if isinstance(term, Var):
        return Var(f"{tag}_{term.name}")
    if isinstance(term, Func):
        return Func(term.name, [_rename(a, tag) for a in term.args])
    return term


def _lit(lit_str, tag, flip=False):
    p = parse_literal(lit_str)
    return Predicate(p.name, [_rename(a, tag) for a in p.args],
                     negative=p.negative ^ flip)


def rule_clauses(body, target, tag):
    """CNF of (E1 ∧ ... ∧ En) → t, each Ei a backbone clause 'a|b|...':
    one clause {¬e1, ..., ¬en, t} per choice of one literal from each Ei."""
    elems = [[l for l in e.split("|") if l.strip()] for e in body]
    head = _lit(target, tag)
    clauses = []
    for choice in product(*elems):
        preds = {_lit(l, tag, flip=True) for l in choice} | {head}
        neg = {(p.name, tuple(p.args)) for p in preds if p.negative}
        if any((p.name, tuple(p.args)) in neg for p in preds if not p.negative):
            continue                                   # tautology
        clauses.append(Statement(preds))
    return clauses


# ---------------------------------------------------------------- the check
def kb_statements(trace):
    """Premise clauses P of a refutation trace (initial KB minus the
    negated-query clauses)."""
    query = {e.result for e in trace if e.rule == "add_negated_query"}
    return [e.result for e in trace
            if e.rule == "initial_KB" and str(e.result) not in query]


def check_consistency(kb_stmts, proof, max_clauses):
    """proof: list of {"body": [...], "target": ...} (search.proof_rules).
    Returns "inconsistent" | "consistent" | "unknown" | "error: ..."."""
    try:
        support = []
        for k, a in enumerate(proof):
            support += rule_clauses(a["body"], a["target"], f"h{k}")
        if not support:
            return "consistent"
        refuted, trace = FOL_Resolution(set(kb_stmts), support, max_cl=max_clauses)
        if refuted:
            return "inconsistent"
        return "unknown" if trace and trace[-1].rule == "max_clause_limit" else "consistent"
    except Exception as e:                             # report, never fail the example
        return f"error: {type(e).__name__}: {e}"
