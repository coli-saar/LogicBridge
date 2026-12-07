"""Clause layer: unification, Predicate (literal), Statement (clause used by
resolution), Clause (CNF clause with factoring / tautology filter)."""

from .formula import *


# ---------------------------------------------------------------- unification
def unify(t1, t2, subst=None):
    """Unify two terms t1, t2 given substitution subst."""
    if subst is None:
        subst = {}
    t1 = apply_subst(t1, subst)
    t2 = apply_subst(t2, subst)
    if t1 == t2:
        return subst
    if isinstance(t1, Var):
        return unify_var(t1, t2, subst)
    if isinstance(t2, Var):
        return unify_var(t2, t1, subst)
    if isinstance(t1, Const) and isinstance(t2, Const):
        return subst if t1.name == t2.name else False
    if isinstance(t1, Func) and isinstance(t2, Func):
        if t1.name != t2.name or len(t1.args) != len(t2.args):
            return False
        for a, b in zip(t1.args, t2.args):
            subst = unify(a, b, subst)
            if subst is False:
                return False
        return subst
    return False


def unify_var(var, x, subst):
    if var in subst:
        return unify(subst[var], x, subst)
    if isinstance(x, Var) and x in subst:
        return unify(var, subst[x], subst)
    if occurs_check(var, x, subst):
        return False
    subst[var] = x
    return subst


def occurs_check(var, term, subst):
    term = apply_subst(term, subst)
    if var == term:
        return True
    if isinstance(term, Func):
        return any(occurs_check(var, a, subst) for a in term.args)
    return False


def apply_subst(term, subst):
    if isinstance(term, Var):
        return apply_subst(subst[term], subst) if term in subst else term
    if isinstance(term, Func):
        return Func(term.name, [apply_subst(a, subst) for a in term.args])
    return term


def unify_predicates(p1, p2):
    if p1.name != p2.name or len(p1.args) != len(p2.args):
        return False
    subst = {}
    for a, b in zip(p1.args, p2.args):
        subst = unify(a, b, subst)
        if subst is False:
            return False
    return subst


# ---------------------------------------------------------------- literals / clauses
class Predicate:
    def __init__(self, name, args, negative=False):
        self.name = name.lower()
        self.args = args    # list of Var / Const / Func
        self.negative = negative

    def __eq__(self, other):
        return (self.name == other.name and self.negative == other.negative
                and self.args == other.args)

    def __hash__(self):
        return hash((self.name, self.negative, tuple(self.args)))

    def substitute(self, subst):
        return Predicate(self.name, [apply_subst(a, subst) for a in self.args], self.negative)

    def __str__(self):
        s = "~" if self.negative else ""
        return f"{s}{self.name}({','.join(map(str, self.args))})"


class Statement:
    """A clause as a set of Predicates. str() is the clause's identity in the
    traces and in the Q / ¬Q diff."""

    def __init__(self, predicates=None):
        self.predicate_set = set(predicates) if predicates else set()

    def __str__(self):
        # sorted: with set-iteration order two equal clauses could print
        # differently and be treated as different in the string-based diff.
        return "|".join(sorted(str(p) for p in self.predicate_set))

    def __repr__(self):
        return self.__str__()

    def __eq__(self, other):
        return self.predicate_set == other.predicate_set

    def __hash__(self):
        return hash(tuple(sorted(str(p) for p in self.predicate_set)))

    def add_statement_to_KB(self, KB, KB_HASH):
        KB.add(self)
        for pred in self.predicate_set:
            KB_HASH.setdefault(pred.name, set()).add(self)

    def resolve(self, other):
        """Binary resolvents of self and other; False if the empty clause is
        derived. NOTE: variables of the two parents are not renamed apart and
        no factoring is done, so resolution is sound but not complete."""
        resolvents = set()
        for p1 in self.predicate_set:
            for p2 in other.predicate_set:
                if p1.name == p2.name and (p1.negative ^ p2.negative):
                    subst = unify_predicates(p1, p2)
                    if subst is False:
                        continue
                    new_literals = (
                        [q.substitute(subst) for q in self.predicate_set if q != p1]
                        + [q.substitute(subst) for q in other.predicate_set if q != p2])
                    if len(new_literals) == 0:
                        return False
                    resolvents.add(Statement(new_literals))
        return resolvents

    def get_resolving_clauses(self, KB_HASH):
        resolving_clauses = set()
        for predicate in self.predicate_set:
            if predicate.name in KB_HASH:
                resolving_clauses |= KB_HASH[predicate.name]
        return resolving_clauses


class Clause:
    """CNF clause from the converter: duplicates factored out, tautologies
    marked invalid."""

    def __init__(self, literals, parents=None, pivot=None, source="kb"):
        lits = self.factor(literals)
        if self.is_tautology(lits):
            self.literals = tuple()
            self.valid = False
            return
        self.valid = True
        self.literals = tuple(sorted(lits, key=str))
        self.parents = parents or []
        self.pivot = pivot
        self.source = source

    def normalize_literal(self, lit):
        while isinstance(lit, Not) and isinstance(lit.sub, Not):
            lit = lit.sub.sub
        return lit

    def factor(self, literals):
        seen, unique = set(), []
        for lit in literals:
            norm = self.normalize_literal(lit)
            if norm not in seen:
                seen.add(norm)
                unique.append(norm)
        return unique

    def is_tautology(self, literals):
        seen_pos, seen_neg = set(), set()
        for lit in literals:
            if isinstance(lit, Not):
                seen_neg.add((lit.sub.name, tuple(lit.sub.args)))
            else:
                seen_pos.add((lit.name, tuple(lit.args)))
        return len(seen_pos & seen_neg) > 0

    def __repr__(self):
        if not self.literals:
            return "Clause(⊥)"
        return "Clause(" + " ∨ ".join(map(str, self.literals)) + ")"

    def __eq__(self, other):
        return isinstance(other, Clause) and self.literals == other.literals

    def __hash__(self):
        return hash(self.literals)


def clause_to_statement(clause):
    if not getattr(clause, "valid", False):
        return None
    preds = []
    for lit in clause.literals:
        if isinstance(lit, Not):
            preds.append(Predicate(lit.sub.name, lit.sub.args, negative=True))
        else:
            preds.append(Predicate(lit.name, lit.args, negative=False))
    return Statement(preds)
