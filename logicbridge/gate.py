"""Plausibility gate: decides whether the abduction search may assume a
candidate rule (or, with --allow_facts, a bare fact).

    bare fact
        FOL -> NL -> fact check (YES only if true without reasoning from
        the context)

    short rule (<= K body literals)
        FOL -> NL -> rule check (YES only if necessarily true by commonsense)
    long rule (K+1 body literals, only with predicate invention)
        judged directly first; if rejected, (A ∧ B ∧ C) → T is accepted iff
        the LLM finds a concrete P with (A ∧ B) → P and P ∧ C → T, P not a
        predicate of the rule, and each of the two short rules passes the
        rule check on its own.

Ablations: fol2nl=False gives the judge the FOL instead of its NL;
implication_form=False gives it the clausal form ¬A ∨ ¬B ∨ C.
"""

import re
from itertools import combinations

from .abduction.render import to_readable_fol, render_for_judge
from .llm import judge


# ---------------------------------------------------------------- rule strings
def _parse_rule_fol(rule_fol):
    """'A ∧ B ∧ D → C' -> ([A, B, D], C). Tolerates one outer paren layer
    around the antecedent; (None, None) if there is no implication."""
    if "→" not in rule_fol:
        return None, None
    left, right = rule_fol.rsplit("→", 1)
    left, right = left.strip(), right.strip()
    if left.startswith("(") and left.endswith(")"):
        depth, ok = 0, True
        for i, c in enumerate(left):
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0 and i != len(left) - 1:
                    ok = False
                    break
        if ok:
            left = left[1:-1].strip()
    atoms, cur, depth = [], "", 0
    for c in left:
        if c == "∧" and depth == 0:
            atoms.append(cur.strip())
            cur = ""
        else:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            cur += c
    if cur.strip():
        atoms.append(cur.strip())
    return atoms, right


def enumerate_split_skeletons(rule_fol, max_body_preds=2, p_symbol="P"):
    """All single-P splits front → P ; P ∧ rear → C of the rule, with
    |front| <= K and |rear| + 1 <= K (P counts)."""
    atoms, target = _parse_rule_fol(rule_fol)
    if not atoms:
        return []
    idx = list(range(len(atoms)))
    skeletons, seen = [], set()
    for r in range(1, len(atoms) + 1):
        for front_idx in combinations(idx, r):
            front = [atoms[i] for i in front_idx]
            rear = [atoms[i] for i in idx if i not in front_idx]
            if len(front) > max_body_preds or len(rear) + 1 > max_body_preds:
                continue
            key = (tuple(front), tuple(rear))
            if key in seen:
                continue
            seen.add(key)
            rule1 = (f"({' ∧ '.join(front)}) → {p_symbol}"
                     if len(front) > 1 else f"{front[0]} → {p_symbol}")
            rule2 = (f"({p_symbol} ∧ " + " ∧ ".join(rear) + f") → {target}"
                     if rear else f"{p_symbol} → {target}")
            skeletons.append({"rule1_fol": rule1, "rule2_fol": rule2})
    return skeletons


def render_skeleton_fol(skeleton):
    return f"Rule 1: {skeleton['rule1_fol']}\nRule 2: {skeleton['rule2_fol']}"


def to_clausal(implication):
    """A ∧ B → C  ->  ¬A ∨ ¬B ∨ C (ablation no_implication). A literal ¬X in
    the body becomes X; a quantified head such as ∃y (C) is kept as one
    disjunct. Not an implication -> unchanged."""
    atoms, head = _parse_rule_fol(implication)
    if not atoms:
        return implication
    neg = [a[1:].strip() if a.startswith("¬") else f"¬{a}" for a in atoms]
    return " ∨ ".join(dict.fromkeys(neg + [head]))     # (A ∧ ¬C) → C: C only once


# ---------------------------------------------------------------- gate
def make_gate(context_nl, context_fol, trace_log, rule_sys, nl_cache=None,
              invent_predicates=False, invent_min_body=3, sk_desc=None,
              fol2nl=True, implication_form=True, verbose=True):
    """Returns gate(rule_fol, goal, body) -> bool for the abduction search.
    Every decision is appended to trace_log. rule_sys: system prompt of the
    rule check. sk_desc (from skolem_descriptions) describes the Skolem
    individuals a rule mentions. Rules with >= invent_min_body body literals
    may be accepted through predicate invention (with invent_predicates)."""
    if nl_cache is None:
        nl_cache = {}

    def to_nl(key, fol):
        """NL of `fol`, cached under the readable FOL `key` (also used by the
        pipeline to look up the NL of adopted rules)."""
        nl = nl_cache.get(key)
        if nl is None:
            nl = judge.fol_to_nl(context_nl, context_fol, fol) if fol2nl else fol
            nl_cache[key] = nl
        return nl

    def verify_split(core, parsed_s, info):
        """An invention YES is only a proposal: P must be new to the rule
        (P := the target would make rule 2 'T → T'), and each of the two
        instantiated rules must pass the rule check on its own."""
        rule_preds = {p.lower() for p in re.findall(r"(\w+)\(", core)}
        names = {m.group(1).lower() for p in parsed_s.invented_predicates
                 for m in [re.match(r"\s*¬?\s*(\w+)", p)] if m}
        if not names:
            info["reason"] = "no invented predicate"
            return False
        if names & rule_preds:
            info["reason"] = f"P reuses a predicate of the rule: {sorted(names & rule_preds)}"
            return False
        if len(parsed_s.split_premises_fol) != 2:
            info["reason"] = "the split is not two rules"
            return False
        for sub in parsed_s.split_premises_fol:
            sub_judged = sub if implication_form else to_clausal(sub)
            if not judge.check_rule(to_nl(sub, sub_judged), rule_sys):
                info["reason"] = f"split rule rejected: {sub}"
                return False
        return True

    def gate(rule_fol, goal, body):
        is_fact = "→" not in rule_fol
        readable = to_readable_fol(rule_fol)            # logs / output
        judged, core, where = render_for_judge(rule_fol, sk_desc)   # what the judge sees
        if not is_fact and not implication_form:
            # ablation: same rule, clausal form (quantifier prefix and the
            # Skolem 'where' description are kept)
            judged = judged.replace(core, to_clausal(core), 1)

        # 1) FOL -> NL
        try:
            cand_nl = to_nl(readable, judged)
        except Exception as e:
            if verbose:
                print(f"    -> NL-gen ERROR {e}")
            trace_log.append({"fol": readable, "judged_fol": judged,
                              "error": f"fol2nl:{e}", "plausible": False})
            return False
        if verbose:
            print(f"    goal : {to_readable_fol(goal)}\n    {'fact' if is_fact else 'rule'} : "
                  f"{judged}\n    NL   : {cand_nl}")

        n_body = sum(len(e.split("|")) for e in body)
        entry = {"kind": "fact" if is_fact else "rule", "fol": readable, "judged_fol": judged, "nl": cand_nl,
                 "goal": to_readable_fol(goal), "body": [to_readable_fol(b) for b in body]}
        long_rule = not is_fact and invent_predicates and n_body >= invent_min_body

        # 2) direct check
        try:
            ok = (judge.check_fact(context_nl, cand_nl) if is_fact
                  else judge.check_rule(cand_nl, rule_sys))
        except Exception as e:
            if verbose:
                print(f"    -> judge ERROR {e}")
            trace_log.append({**entry, "error": f"judge:{e}", "plausible": False})
            return False
        if verbose:
            print(f"    -> LLM plausible: {ok}")
        trace_log.append({**entry, "plausible": ok, "via": "direct"})
        if ok or not long_rule:
            return ok

        # 3) long rule rejected: predicate invention, pairing two body
        # literals into a new P so that both resulting rules stay short
        skeletons = enumerate_split_skeletons(core, max_body_preds=2)
        if verbose:
            print(f"    -> rejected; trying {len(skeletons)} split skeleton(s)")
        for sk in skeletons:
            sk_text = render_skeleton_fol(sk) + (f"\nwhere {where}" if where else "")
            if verbose:
                print(f"    [skeleton] {sk['rule1_fol']}  ||  {sk['rule2_fol']}")
            sk_info = {}
            try:
                ok_s, parsed_s = judge.check_invent_skeleton(context_nl, sk_text)
                if ok_s:
                    ok_s = verify_split(core, parsed_s, sk_info)
                    if not ok_s and verbose:
                        print(f"      -> split rejected: {sk_info.get('reason')}")
            except Exception as e:
                if verbose:
                    print(f"      -> invent ERROR {e}")
                trace_log.append({"fol": readable, "skeleton": sk_text,
                                  "error": f"invent:{e}", "plausible": False})
                continue
            if ok_s:
                inv = {"skeleton": sk_text,
                       "invented_predicates": list(parsed_s.invented_predicates),
                       "split_premises_fol": list(parsed_s.split_premises_fol),
                       "split_premises_nl": list(parsed_s.split_premises_nl)}
                if verbose:
                    print(f"      -> invented P: {inv['invented_predicates']}")
                    print(f"         split_fol : {inv['split_premises_fol']}")
                trace_log.append({**entry, **inv, "plausible": True, "via": "invent"})
                return True
            if sk_info:
                trace_log.append({"fol": readable, "skeleton": sk_text,
                                  "invented_predicates": list(parsed_s.invented_predicates),
                                  "split_premises_fol": list(parsed_s.split_premises_fol),
                                  "plausible": False, "via": "invent_rejected", **sk_info})

        if verbose:
            print("    -> LLM plausible: False (no skeleton worked)")
        trace_log.append({**entry, "plausible": False, "via": "invent_exhausted"})
        return False

    return gate
