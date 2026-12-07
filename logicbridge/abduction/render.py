"""
Given a cnf2fol-style implication string that may contain Var(name)
and/or Func(sk, [...]) tokens, prepend a prenex quantifier prefix:

    ∀X1 ∀Z3 ... ∃sk_a ∃sk_b (body with Func rewritten to Var)

Rules
-----
* Every Var(name) in the clause  →  ∀name
* Every Func(sk, [...])          →  ∃sk prefix + Func(...) rewritten to Var(sk)
                                     args are discarded
* ∀ quantifiers before ∃ quantifiers (standard prenex order)
* Ordering within each group is deterministic (sorted by name/int suffix)
* Pass-through if no Var or Func found
"""

import re

# ── regexes ────────────────────────────────────────────────────────────────────

VAR_RE_NAME = re.compile(r"Var\(([A-Za-z_][A-Za-z0-9_]*)\)")
FUNC_RE     = re.compile(
    r"Func\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\[([^\]]*)\]\s*\)"
)

# ── helpers ────────────────────────────────────────────────────────────────────

def _var_sort_key(name: str):
    """Sort by letter prefix then integer suffix so X2 < X10, Z1 < Z2."""
    m = re.fullmatch(r"([A-Za-z_]+)(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def _collect_vars(s: str) -> list[str]:
    """All Var(name) names in *s*, deduplicated and sorted."""
    names = dict.fromkeys(VAR_RE_NAME.findall(s))   # preserves first-occurrence order
    return sorted(names, key=_var_sort_key)


def _collect_funcs(s: str) -> list[str]:
    """Skolem function names in *s*, deduplicated in order of first appearance."""
    seen, result = set(), []
    for m in FUNC_RE.finditer(s):
        name = m.group(1)
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def _replace_funcs(s: str) -> str:
    """Replace every Func(sk, [...]) with Var(sk) — args discarded."""
    return FUNC_RE.sub(lambda m: f"Var({m.group(1)})", s)

# ── public API ─────────────────────────────────────────────────────────────────

def quantify_clause(clause: str) -> str:
    """
    Add a prenex quantifier prefix to a cnf2fol-style formula string.

    Parameters
    ----------
    clause : output of cnf2fol() — uses ¬ ∧ ∨ →, may contain
             Var(name) and/or Func(sk, [...]) tokens anywhere.

    Returns
    -------
    Quantified string, or *clause* unchanged if no Var/Func present.
    """
    var_names  = _collect_vars(clause)
    func_names = _collect_funcs(clause)

    # Func names will become Var(sk) in the body — exclude them from ∀ prefix
    func_name_set = set(func_names)
    forall_vars   = [v for v in var_names if v not in func_name_set]

    if not forall_vars and not func_names:
        return clause                               # nothing to do

    body = _replace_funcs(clause)

    forall_prefix = " ".join(f"∀{v}" for v in forall_vars)
    exists_prefix = " ".join(f"∃{f}" for f in func_names)
    prefix        = " ".join(p for p in (forall_prefix, exists_prefix) if p)

    return f"{prefix} ({body})"


def quantify_sentences(sentences: list[str]) -> list[str]:
    """Apply quantify_clause to every sentence in the list."""
    return [quantify_clause(s) for s in sentences]


def clean_fol(fol_str):
    """Strip Const(...) / Var(...) / argument-less Func(sk, []) wrappers."""
    s = fol_str
    s = re.sub(r"Const\(([^)]+)\)", r"\1", s)
    s = re.sub(r"Func\((sk[a-zA-Z0-9_]*),\s*\[\]\)", r"\1", s)
    s = re.sub(r"Var\(([^)]+)\)", r"\1", s)
    return s


def to_readable_fol(fol_str):
    """Internal clause/rule string -> quantified, readable FOL (logs/output)."""
    return clean_fol(quantify_clause(fol_str))


# ── rendering for the judge ────────────────────────────────────────────────────
#
# quantify_clause puts every Skolem term under one ∃ over the whole rule,
# ∃sk1 (A(sk1) → B(sk1)), which is nearly vacuous and not the assumption the
# search makes. render_for_judge shows what the rule actually says:
#   * sk1, sk2(...)   Skolem terms from the premises / negated query: one
#                     specific individual -> kept as a name, described by the
#                     ground facts about it ("where sk1 is ...")
#   * sk_obs_*        witness chosen by the search for the goal:
#                     in the body too -> the general rule, ∀
#                     head only       -> ∃ on the conclusion: body → ∃y P(y)

def _fol_literal(lit):
    lit = lit.strip()
    return f"¬{lit[1:]}" if lit.startswith("~") else lit


def _name_skolems(s):
    """Func(sk1, []) -> sk1 ; Func(sk2, [Var(x)]) -> sk2(Var(x))"""
    return FUNC_RE.sub(lambda m: f"{m.group(1)}({m.group(2).strip()})"
                       if m.group(2).strip() else m.group(1), s)


def skolem_descriptions(*traces):
    """sk name -> 'p(sk1,a) ∧ q(sk1)': the unit clauses of the premises and
    negated query (initial clauses of the refutation traces) about it. For a
    Skolem function sk2(x) these contain x ('advises(sk2(x),x)')."""
    facts = {}
    for trace in traces:
        for entry in trace:
            if entry.rule not in ("initial_KB", "add_negated_query"):
                continue
            s = str(entry.result)
            if "|" in s:
                continue
            for name in set(re.findall(r"Func\((sk\w*),", s)):
                lits = facts.setdefault(name, [])
                lit = _fol_literal(clean_fol(_name_skolems(s)))
                if lit not in lits:
                    lits.append(lit)
    # sorted: trace order follows set iteration, which depends on PYTHONHASHSEED
    return {name: " ∧ ".join(sorted(lits)) for name, lits in facts.items()}


def render_for_judge(rule_str, sk_desc=None):
    """Internal rule/fact string -> (text, core, where) for the judge.
    text  = full rendering: '∀x (core) where sk1 is ...'
    core  = the bare implication, no quantifier prefix / where-clause
            (used to build predicate-invention skeletons)
    where = description of the named Skolem individuals ('' if none)"""
    sk_desc = sk_desc or {}
    if "→" in rule_str:
        ante, cons = rule_str.rsplit("→", 1)
    else:
        ante, cons = "", rule_str
    head_obs = [n for n in dict.fromkeys(re.findall(r"Func\((sk_obs_\w*),", cons))
                if not re.search(rf"Func\({re.escape(n)},", ante)]
    named = {}                                   # sk name -> is a function

    def sub(m):
        name, args = m.group(1), m.group(2).strip()
        if name.startswith("sk_obs_"):
            return f"Var({name})"
        named[name] = named.get(name, False) or bool(args)
        return f"{name}({args})" if args else name

    ante, cons = FUNC_RE.sub(sub, ante), FUNC_RE.sub(sub, cons)
    forall = [v for v in _collect_vars(ante + " " + cons) if v not in head_obs]
    cons = clean_fol(cons).strip()
    for n in head_obs:
        cons = f"∃{n} ({cons})"
    core = f"{clean_fol(ante).strip()} → {cons}" if ante else cons

    text = f"{' '.join(f'∀{v}' for v in forall)} ({core})" if forall else core
    def describe(n):
        what = ("a function giving, for each argument, a specific individual"
                if named[n] else "a specific individual")
        return f"{n} is {what} such that {sk_desc[n]}" if sk_desc.get(n) else f"{n} is {what}"

    where = "; ".join(describe(n) for n in named)
    if where:
        text = f"{text} where {where}"
    return text, core, where
