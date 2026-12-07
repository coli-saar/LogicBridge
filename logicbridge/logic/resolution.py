"""Deduction: two set-of-support refutations, KB ∪ CNF(¬Q) and KB ∪ CNF(Q).

    refute(¬Q) only -> "True"      refute(Q) only -> "False"
    neither         -> "Uncertain" both           -> "Wrong Proof." (KB inconsistent)

Each refutation keeps a trace; when it saturates without the empty clause the
last entry ("no_progress", or "max_clause_limit" if it hit the clause budget)
holds the active clauses that the abduction step starts from.
"""

import copy

from .formula import *
from .parser import parse_fol
from .cnf import CNFConverter
from .clause import Clause, clause_to_statement

# saturation bound: a refutation that does not exist (e.g. with transitivity
# rules) could otherwise run forever. Override per call (--max_clauses).
DEFAULT_MAX_CLAUSES = 3000


class TraceEntry:
    def __init__(self, rule, parents=None, result=None, details=None):
        self.rule = rule
        self.parents = parents or []
        self.result = result
        self.details = details or {}

    def __repr__(self):
        return f"[{self.rule}] parents={self.parents}, result={self.result}, details={self.details}"


def prepare_knowledgebase(fol_sentences, converter):
    KB, KB_HASH = set(), {}
    asts = [parse_fol(s) for s in fol_sentences]
    kb_ast = asts[0]
    for a in asts[1:]:
        kb_ast = And(kb_ast, a)
    for lits in converter.extract_clauses(converter.convert(kb_ast)):
        stmt = clause_to_statement(Clause(lits))
        if stmt:                                   # tautologies are dropped
            stmt.add_statement_to_KB(KB, KB_HASH)
    return KB, KB_HASH


def prepare_query(fol_sentence, converter):
    """CNF of ¬(fol_sentence), as Statements."""
    cnf_ast = converter.convert(Not(parse_fol(fol_sentence)))
    stmts = []
    for lits in converter.extract_clauses(cnf_ast):
        stmt = clause_to_statement(Clause(lits, source="negated_query"))
        if stmt:
            stmts.append(stmt)
    return stmts


def FOL_Resolution(KB, query_statements, trace=None, max_cl=DEFAULT_MAX_CLAUSES):
    """Set-of-support saturation: each round resolves every clause against the
    clauses that are new since the previous round (starting from ¬query).
    Returns (refuted: bool, trace)."""
    if trace is None:
        trace = []
    KB_HASH = {}

    for qs in query_statements:
        qs.add_statement_to_KB(set(), KB_HASH)
        KB.add(qs)
        trace.append(TraceEntry(rule="add_negated_query", result=str(qs),
                                details={"note": "negated query clause added"}))
    for stmt in KB:
        trace.append(TraceEntry(rule="initial_KB", result=stmt))

    while True:
        if max_cl is not None and len(KB) > max_cl:
            trace.append(TraceEntry(
                rule="max_clause_limit",
                details={"note": f"KB size exceeded max_cl={max_cl}",
                         "KB_size": len(KB),
                         "active_clauses": list(KB)}))
            return False, trace

        history = {}
        new_set = set()
        blocked_pairs = []

        for s1 in KB:
            candidates = s1.get_resolving_clauses(KB_HASH)
            if not candidates:
                for lit in s1.predicate_set:
                    blocked_pairs.append({"literal": lit, "clause": s1})

            for s2 in candidates:
                if s1 is s2:
                    continue
                key1, key2 = str(s1), str(s2)
                if key2 in history and key1 in history[key2]:
                    continue
                if key1 in history and key2 in history[key1]:
                    continue
                history.setdefault(key1, set()).add(key2)

                resolvents = s1.resolve(s2)

                pivot = None
                for L1 in s1.predicate_set:
                    for L2 in s2.predicate_set:
                        if L1.name == L2.name and (L1.negative ^ L2.negative):
                            pivot = str(L1)
                            break
                    if pivot:
                        break

                if resolvents is False:
                    trace.append(TraceEntry(rule="resolution", parents=[str(s1), str(s2)],
                                            result="∅",
                                            details={"note": "empty clause derived", "pivot": pivot}))
                    return True, trace

                for r in resolvents:
                    new_set.add(r)
                    trace.append(TraceEntry(rule="resolution", parents=[str(s1), str(s2)],
                                            result=str(r), details={"pivot": pivot}))

        if new_set.issubset(KB):
            trace.append(TraceEntry(rule="no_progress",
                                    details={"active_clauses": list(KB),
                                             "blocked_pairs": blocked_pairs}))
            return False, trace

        new_set -= KB
        for stmt in new_set:
            trace.append(TraceEntry(rule="add_to_KB", result=str(stmt)))

        KB_HASH = {}
        for stmt in new_set:
            stmt.add_statement_to_KB(set(), KB_HASH)
        KB |= new_set


def run_resolution(query_string, kb_sentences, max_clauses=DEFAULT_MAX_CLAUSES):
    """Returns (result, trace_Q, trace_notQ):
    trace_Q    = refutation of KB ∪ CNF(¬Q)  (succeeds -> Q follows)
    trace_notQ = refutation of KB ∪ CNF(Q)   (succeeds -> ¬Q follows)"""
    # one converter per call: a shared one would mix Skolem / variable
    # names of examples processed in parallel threads
    converter = CNFConverter()
    KB, _ = prepare_knowledgebase(kb_sentences, converter)

    KB_org = copy.deepcopy(KB)
    KB_neg = copy.deepcopy(KB)
    pos_query_statements = prepare_query(query_string, converter)
    neg_query_statements = prepare_query(f"¬({query_string})", converter)

    result_org, trace_org = FOL_Resolution(KB_org, pos_query_statements, max_cl=max_clauses)
    result_neg, trace_neg = FOL_Resolution(KB_neg, neg_query_statements, max_cl=max_clauses)

    if result_org and not result_neg:
        return "True", trace_org, trace_neg
    if not result_org and result_neg:
        return "False", trace_org, trace_neg
    if not result_org and not result_neg:
        return "Uncertain", trace_org, trace_neg
    return "Wrong Proof.", trace_org, trace_neg
