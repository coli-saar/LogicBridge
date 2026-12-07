"""Disjunctive multi-premise abductive search.

* BACKBONE elements are clauses (unit or disjunction) from active_Q ∩
  active_notQ (premises entailed by the KB), plus every unit clause of
  active_Q, i.e. of the refutation being closed (S1). A fact derived only
  in S1 is a valid building block: the rule
  is used inside the same refutation, so S1 ∪ {rules} ⊢ ⊥ still holds.
* GOALS are the literals of the diff_Q clauses. To resolve goal g we must
  prove its complement target = ¬g with quantifier roles flipped
  (Skolem -> universal Var(Z_sk), Var -> fresh witness Func(sk_obs_v, [])).
* A candidate RULE is (elem1 ∧ elem2 ∧ ...) → target, a conjunction of
  backbone elements with at most max_body_literals literals in total, after
  unifying same-predicate literals so the rule is connected.
* Candidates are ranked and sent to the plausibility gate; the first one it
  accepts proves the target, which then joins the backbone ("reflux").
  A goal, once proven, is struck from every diff clause containing it; the
  first diff clause with no literals left closes the refutation -> success.
"""

import re
import heapq
import itertools
from itertools import combinations
from collections import defaultdict


# ---------------------------------------------------------------- literal strings
def extract_constants(s):
    return set(re.findall(r"Const\(([^)]+)\)", s))


def extract_vars(s):
    return set(re.findall(r"Var\(([^)]+)\)", s))


def extract_skolems(s):
    return set(re.findall(r"Func\((sk[a-zA-Z0-9_]*),", s))


def parse_literal(lit_str):
    is_neg = lit_str.startswith("~")
    pred_match = re.match(r"~?(\w+)\(", lit_str)
    pred = pred_match.group(1) if pred_match else None
    args_str = re.search(r"\((.*)\)", lit_str).group(1)
    args, current, depth = [], '', 0
    for c in args_str:
        if c == ',' and depth == 0:
            args.append(current.strip())
            current = ''
        else:
            current += c
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
    if current:
        args.append(current.strip())
    return pred, args, is_neg


def clause_literals(clause_str):
    return [l.strip() for l in clause_str.split("|") if l.strip()]


def literal_terms(lit_str):
    return extract_constants(lit_str) | extract_skolems(lit_str) | extract_vars(lit_str)


def complement_literal(lit):
    lit = lit.strip()
    return lit[1:] if lit.startswith("~") else f"~{lit}"


def negate_lit_quantifier(lit_str):
    """Flip polarity and swap quantifier role of each argument:
    Skolem Func(sk..,..) -> universal Var(Z_sk..); Var(v) -> Func(sk_obs_v, [])."""
    pred, args, is_neg = parse_literal(lit_str)
    new_args = []
    for arg in args:
        if "Func(" in arg:
            m = re.search(r"Func\((sk[a-zA-Z0-9_]*)", arg)
            new_args.append(f"Var(Z_{m.group(1) if m else 'gen'})")
        elif "Var(" in arg:
            v_id = re.search(r"Var\(([^)]+)\)", arg).group(1)
            new_args.append(f"Func(sk_obs_{v_id}, [])")
        else:
            new_args.append(arg)
    prefix = "" if is_neg else "~"
    return f"{prefix}{pred}({','.join(new_args)})"


# ---------------------------------------------------------------- connectivity
# Unification between argument terms when aligning same-predicate literals:
#   Var ↔ anything : Var binds        Const ↔ Const : only if identical
#   Func ↔ Func    : identifiable     Const ↔ Func  : not allowed
def _arg_kind(arg):
    if arg.startswith("Var("):
        return "var"
    if arg.startswith("Const("):
        return "const"
    if arg.startswith("Func("):
        return "func"
    return "other"


def _can_unify_args(a, b, subst):
    a = subst.get(a, a)
    b = subst.get(b, b)
    if a == b:
        return subst
    ka, kb = _arg_kind(a), _arg_kind(b)
    if ka == "var":
        s = dict(subst); s[a] = b; return s
    if kb == "var":
        s = dict(subst); s[b] = a; return s
    if ka == "func" and kb == "func":
        s = dict(subst); s[a] = b; return s
    return None


def _resolve_term(a, subst):
    seen = set()
    while a in subst and a not in seen:
        seen.add(a)
        a = subst[a]
    return a


def connectivity_unify(body_elements, target):
    """Maximal positional unification of same-predicate literals, then a
    connectivity check (edge = shared argument). Returns σ or None."""
    lits = [l for e in body_elements for l in clause_literals(e)] + [target]
    n = len(lits)
    if n <= 1:
        return {}
    parsed = [parse_literal(l) for l in lits]

    subst = {}
    changed = True
    while changed:
        changed = False
        for i in range(n):
            pi, ai, _ = parsed[i]
            for j in range(i + 1, n):
                pj, aj, _ = parsed[j]
                if pi != pj or len(ai) != len(aj):
                    continue
                for a, b in zip(ai, aj):
                    ra, rb = _resolve_term(a, subst), _resolve_term(b, subst)
                    if ra == rb:
                        continue
                    s = _can_unify_args(ra, rb, subst)
                    if s is not None and s != subst:
                        subst = s
                        changed = True

    args_res = [{_resolve_term(a, subst) for a in parsed[k][1]} for k in range(n)]
    in_comp = {0}
    grew = True
    while grew and len(in_comp) < n:
        grew = False
        for j in range(n):
            if j not in in_comp and any(args_res[j] & args_res[i] for i in in_comp):
                in_comp.add(j)
                grew = True
    return subst if len(in_comp) == n else None


def target_binding_ok(target, target_u):
    """A target argument Var(Z_sk) stands for the specific Skolem witness
    sk of the goal. Unification may keep it universal or bind it back to sk,
    but binding it to another constant / Skolem proves a different instance
    (goal ~P(sk1), rule proves P(a)) while the goal was still marked closed."""
    _, t_args, _ = parse_literal(target)
    _, u_args, _ = parse_literal(target_u)
    for a, b in zip(t_args, u_args):
        if a.startswith("Var(Z_") and not b.startswith("Var("):
            sk = a[len("Var(Z_"):-1]
            if not re.match(rf"Func\({re.escape(sk)}\s*,", b):
                return False
    return True


def apply_subst_to_literal(lit, subst):
    pred, args, is_neg = parse_literal(lit)
    prefix = "~" if is_neg else ""
    return f"{prefix}{pred}({','.join(_resolve_term(a, subst) for a in args)})"


def apply_subst_to_element(elem_clause, subst):
    return " | ".join(apply_subst_to_literal(l, subst) for l in clause_literals(elem_clause))


# ---------------------------------------------------------------- rule rendering
def _lit_to_fol(lit):
    lit = lit.strip()
    return f"¬{lit[1:]}" if lit.startswith("~") else lit


def element_to_fol(elem_clause):
    """unit A -> A ; disjunction A | B -> (A ∨ B)"""
    lits = clause_literals(elem_clause)
    if len(lits) == 1:
        return _lit_to_fol(lits[0])
    return "(" + " ∨ ".join(_lit_to_fol(l) for l in lits) + ")"


def build_rule_fol(body_elements, goal_lit):
    """(elem1 ∧ elem2 ∧ ...) → goal, as one FOL string (not CNF)."""
    antecedent = " ∧ ".join(element_to_fol(e) for e in body_elements)
    consequent = _lit_to_fol(goal_lit)
    if len(body_elements) == 1 and len(clause_literals(body_elements[0])) == 1:
        return f"{antecedent} → {consequent}"
    return f"({antecedent}) → {consequent}"


# ---------------------------------------------------------------- backbone / bodies
def element_litcount(elem_clause):
    return len(clause_literals(elem_clause))


def build_backbone(diff_result):
    """Returns (elements, s1_only_units). Elements: intersection clauses
    followed by the unit clauses that occur only in active_Q (S1)."""
    inter = set(diff_result.get("intersection")
                or (set(diff_result["active_Q"]) & set(diff_result["active_notQ"])))
    elems = []
    for c in sorted(inter):
        c = c.strip()
        if not c:
            continue
        elems.append(c)
    # facts derived only in S1: without them a KB that entails no ground
    # fact on its own (only disjunctions) would give no body at all
    s1_only = [c.strip() for c in sorted(set(diff_result["active_Q"]) - inter)
               if c.strip() and element_litcount(c) == 1]
    return elems + s1_only, set(s1_only)


def enumerate_bodies(backbone_elems, max_body_literals=2):
    """Every conjunction of backbone elements with total literal count <=
    max_body_literals (unit = 1, k-disjunction = k)."""
    n = len(backbone_elems)
    counts = [element_litcount(e) for e in backbone_elems]
    for r in range(1, n + 1):
        if r > max_body_literals:      # every element costs >= 1 literal
            break
        for idx_combo in combinations(range(n), r):
            if sum(counts[i] for i in idx_combo) <= max_body_literals:
                yield [backbone_elems[i] for i in idx_combo]


# ---------------------------------------------------------------- search
def default_plausibility(rule_fol, goal_lit, body_elements):
    return True


class DisjunctiveAbductiveSearch:
    def __init__(self, diff_Q, backbone_elems, plausibility=default_plausibility,
                 max_body_literals=2, allow_direct_fact=False, direct_body_literals=None,
                 verbose=False, s1_only_units=None):
        self.plausible = plausibility
        # units derived only in S1 (not entailed by the KB alone): body
        # material, but no evidence that a target is inconsistent with the KB
        self.s1_only = set(s1_only_units or ())
        self.max_body_literals = max_body_literals
        self.allow_direct_fact = allow_direct_fact
        # bodies longer than this (only reachable via predicate invention) are
        # ranked after all shorter ones; None = no such preference
        self.direct_body_literals = direct_body_literals
        self.verbose = verbose

        self.backbone = list(dict.fromkeys(e.strip() for e in backbone_elems))
        # 0 = original/intersection fact, 1 = admitted during search (reflux)
        self.elem_source = {e: 0 for e in self.backbone}
        self.abduced = []
        self.backbone_trace = list(self.backbone)
        self.proven_goals = set()
        self.proof_of = {}
        self.resolved_clause = None
        self.admitted_targets = set()
        self.target_to_goal = {}
        self.goal_body_targets = {}

        # diff clauses with remaining-literal tracking
        self.clauses = {}
        self.remaining = {}
        self.active = set()
        self.lit_to_clauses = defaultdict(set)
        for cid, cl in enumerate(sorted(diff_Q)):
            lits = clause_literals(cl)
            if not lits:
                continue
            self.clauses[cid] = lits
            self.remaining[cid] = set(lits)
            self.active.add(cid)
            for lit in lits:
                self.lit_to_clauses[lit].add(cid)

        self.check_cache = {}
        # rule_fol -> body before unification with the target: its elements are
        # backbone strings, so admitted (reflux) targets can be recognised in it
        self.body_src = {}
        self._counter = itertools.count()
        self.worklist = []
        for cid in sorted(self.active):
            for lit in self.clauses[cid]:
                if self._pending(lit):
                    self._push(lit)

    # ---- worklist ----
    def _rank(self, goal):
        cs = self.lit_to_clauses[goal] & self.active
        if not cs:
            return (float("inf"), 0)
        return (min(len(self.remaining[c]) for c in cs), -len(cs))

    def _push(self, goal):
        heapq.heappush(self.worklist, (self._rank(goal), next(self._counter), goal))

    def _pending(self, goal):
        if goal in self.proven_goals:
            return False
        return any(goal in self.remaining[cid]
                   for cid in self.lit_to_clauses[goal] & self.active)

    # ---- candidate ranking ----
    def _body_overlap(self, body_elements, goal):
        gterms = literal_terms(goal)
        bterms = set()
        for e in body_elements:
            for lit in clause_literals(e):
                bterms |= literal_terms(lit)
        return len(gterms & bterms)

    def _body_source_level(self, body_elements):
        return max((self.elem_source.get(e, 0) for e in body_elements), default=0)

    def _body_disjunction_count(self, body_elements):
        return sum(1 for e in body_elements if element_litcount(e) > 1)

    def _body_has_var(self, body_elements):
        return int(any(extract_vars(e) for e in body_elements))

    def _body_total_literals(self, body_elements):
        return sum(element_litcount(e) for e in body_elements)

    def rank_candidates(self, candidates, goal):
        """Smaller key first: more shared terms with the goal, original facts
        before admitted ones, fewer disjunctions, ground before var-bearing,
        fewer literals. A bare fact (empty body) comes first."""
        def key(item):
            _, body = item
            if not body:
                return (-1, -(10 ** 6), -1, -1, -1, -1)
            needs_invention = (self.direct_body_literals is not None and
                               self._body_total_literals(body) > self.direct_body_literals)
            return (int(needs_invention),
                    -self._body_overlap(body, goal),
                    self._body_source_level(body),
                    self._body_disjunction_count(body),
                    self._body_has_var(body),
                    self._body_total_literals(body))
        return sorted(candidates, key=key)

    def _kb_has(self, lit):
        """lit is a unit entailed by the KB (intersection) or admitted by an
        earlier proof; S1-only units do not count."""
        return lit in self.backbone and lit not in self.s1_only

    # ---- proving one goal ----
    def try_prove(self, goal):
        """Returns (rule_fol, body, target_u) for the first plausible
        candidate, or (None, None, target)."""
        target = negate_lit_quantifier(goal)
        candidates, seen = [], set()
        if self.allow_direct_fact and not self._kb_has(complement_literal(target)):
            fact_fol = _lit_to_fol(target)
            candidates.append((fact_fol, [], target))
            seen.add(fact_fol)
        for body in enumerate_bodies(self.backbone, self.max_body_literals):
            if self._would_cycle(goal, body):
                continue
            subst = connectivity_unify(body, target)
            if subst is None:
                continue
            body_u = [apply_subst_to_element(e, subst) for e in body]
            target_u = apply_subst_to_literal(target, subst)
            if not target_binding_ok(target, target_u):
                continue
            # if every body element contains ¬target, the rule
            # (¬T ∨ R) → T is equivalent to the bare fact T (e.g.
            # P(c) → ¬P(c)), which is offered as such only with allow_direct_fact.
            comp = complement_literal(target_u)
            if all(comp in clause_literals(e) for e in body_u):
                continue
            # a body element that is the unit ¬target is redundant:
            # (A ∧ ¬T) → T ≡ A → T, and that shorter rule is enumerated too.
            # Kept, it would be judged first (more shared terms with the goal)
            # and read as "if A and not T, then T".
            if any(clause_literals(e) == [comp] for e in body_u):
                continue
            # the backbone (entailed by the KB) already contains ¬target as
            # a unit: assuming target makes the KB inconsistent, e.g.
            # (advises(sk1,nora) ∧ specialist(sk1)) → ¬specialist(sk1).
            # An S1-only unit (e.g. the goal itself) is what the refutation
            # contradicts, so it does not count here.
            if self._kb_has(comp):
                continue
            rule_fol = build_rule_fol(body_u, target_u)
            if rule_fol in seen:
                continue
            seen.add(rule_fol)
            candidates.append((rule_fol, body_u, target_u))
            self.body_src.setdefault(rule_fol, list(body))
        if not candidates:
            return None, None, target

        ranked = self.rank_candidates([(rf, b) for rf, b, _ in candidates], target)
        tu_by_rule = {rf: tu for rf, _, tu in candidates}
        for rule_fol, body in ranked:
            target_u = tu_by_rule[rule_fol]
            key = (target_u, rule_fol)
            if key in self.check_cache:
                if self.check_cache[key]:
                    return rule_fol, body, target_u
                continue
            ok = self.plausible(rule_fol, goal, body)
            self.check_cache[key] = ok
            if ok:
                return rule_fol, body, target_u
        return None, None, target

    def _would_cycle(self, goal, body):
        """True if a body element was admitted (reflux) by a proof that
        depends, transitively, on `goal`."""
        for e in body:
            if e not in self.admitted_targets:
                continue
            stack, seen = [e], set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                src_goal = self.target_to_goal.get(cur)
                if src_goal is None:
                    continue
                if src_goal == goal:
                    return True
                for bset in self.goal_body_targets.get(src_goal, []):
                    stack.extend(be for be in bset if be in self.admitted_targets)
        return False

    def _admit(self, goal, rule_fol, body, target):
        self.proven_goals.add(goal)
        self.proof_of[goal] = rule_fol
        self.abduced.append({"rule_fol": rule_fol, "goal": goal,
                             "target": target, "body": list(body),
                             "body_src": self.body_src.get(rule_fol, list(body))})
        # reflux: the proven target is now usable as body material
        if target not in self.elem_source:
            self.backbone.append(target)
            self.elem_source[target] = 1
            self.admitted_targets.add(target)
            self.backbone_trace.append(target)
        self.target_to_goal[target] = goal
        self.goal_body_targets.setdefault(goal, []).append(list(body))

        if self.verbose:
            print(f"  [ADMIT] resolve goal={goal}")
            print(f"          prove target={target}")
            print(f"          rule: {rule_fol}")

        # mark: strike `goal` from every active clause; first empty one wins
        for cid in sorted(self.lit_to_clauses[goal] & self.active):
            self.remaining[cid].discard(goal)
            if self.verbose:
                print(f"          clause {cid} [{' | '.join(self.clauses[cid])}] "
                      f"remaining -> {sorted(self.remaining[cid])}")
            if not self.remaining[cid]:
                self.active.discard(cid)
                if self.resolved_clause is None:
                    self.resolved_clause = cid
                if self.verbose:
                    print(f"          clause {cid} FULLY RESOLVED -> abduction SUCCESS")
                return

        # the backbone grew: retry goals still pending
        for cid in sorted(self.active):
            for g in self.clauses[cid]:
                if self._pending(g):
                    self._push(g)

    def run(self):
        while self.worklist and self.resolved_clause is None:
            goal = heapq.heappop(self.worklist)[2]
            if not self._pending(goal):
                continue
            if self.verbose:
                print(f"\n[try_prove] goal={goal}")
            rule_fol, body, target = self.try_prove(goal)
            if rule_fol is not None:
                self._admit(goal, rule_fol, body, target)
        return self.result()

    def proof_rules(self):
        """The accepted rules the closed clause actually depends on: the rule
        of each of its literals, plus (transitively) the rule that proved each
        admitted target used in a body. Rules accepted for goals of clauses
        that never closed are dropped. In admission order; [] on failure."""
        if self.resolved_clause is None:
            return []
        by_goal = {}
        for a in self.abduced:
            by_goal.setdefault(a["goal"], a)
        needed, stack = set(), list(self.clauses[self.resolved_clause])
        while stack:
            g = stack.pop()
            if g in needed or g not in by_goal:
                continue
            needed.add(g)
            for e in by_goal[g]["body_src"]:
                if e in self.admitted_targets and e in self.target_to_goal:
                    stack.append(self.target_to_goal[e])
        return [a for a in self.abduced if a["goal"] in needed and by_goal[a["goal"]] is a]

    def result(self):
        success = self.resolved_clause is not None
        proof = self.proof_rules()
        return {
            "proof": proof,
            "proof_rules_fol": [a["rule_fol"] for a in proof],
            "abduced": list(self.abduced),
            "abduced_rules_fol": [a["rule_fol"] for a in self.abduced],
            "proven_goals": sorted(self.proven_goals),
            "success": success,
            "resolved_clause": " | ".join(self.clauses[self.resolved_clause]) if success else None,
            "remaining_by_clause": {
                " | ".join(self.clauses[c]): sorted(self.remaining[c])
                for c in sorted(self.active)
            },
            "backbone_trace": list(self.backbone_trace),
            "closed": success,
        }


def abduce(diff_result, plausibility=default_plausibility, max_body_literals=2,
           allow_direct_fact=False, direct_body_literals=None, verbose=False):
    """Run the search on the output of active_clause_diff. Bare facts are
    candidates only with allow_direct_fact."""
    backbone, s1_only = build_backbone(diff_result)
    search = DisjunctiveAbductiveSearch(
        set(diff_result["diff_Q"]), backbone,
        plausibility=plausibility,
        max_body_literals=max_body_literals,
        allow_direct_fact=allow_direct_fact,
        direct_body_literals=direct_body_literals,
        verbose=verbose,
        s1_only_units=s1_only)
    return search.run()
