"""One example through the LogicBridge pipeline.

    resolution (KB ⊢ Q ? KB ⊢ ¬Q ?)
      decided   -> pred = resolution result
      Uncertain -> 0-shot answer picks the orientation to try first
                   orientation 1: abduce rules that close the refutation of
                                  the 0-shot side (¬Q for True/Uncertain,
                                  Q for False)        success -> that answer
                   orientation 2: the opposite side   success -> opposite
                   neither                            -> Uncertain
"""

from .logic.resolution import run_resolution, DEFAULT_MAX_CLAUSES
from .abduction.diff import active_clause_diff
from .abduction.search import abduce
from .abduction.consistency import kb_statements, check_consistency
from .abduction.render import to_readable_fol, render_for_judge, skolem_descriptions
from .gate import make_gate
from .llm import judge


def normalize_list(x):
    if isinstance(x, list):
        return [s.strip() for s in x if isinstance(s, str) and s.strip()]
    if isinstance(x, str):
        return [s.strip() for s in x.split("\n") if s.strip()]
    return []


def process_example(ex, rule_sys, invent_predicates=True, ablation=(), allow_facts=False,
                    max_body_literals=2, max_clauses=DEFAULT_MAX_CLAUSES):
    """Returns (output_record, abduction_log_record or None).
    rule_sys: system prompt of the rule check; max_body_literals (K): longest
    rule body judged directly, K+1 with invent_predicates; allow_facts: bare
    facts are candidates too; max_clauses: clause budget per refutation;
    ablation: subset of {"no_fol2nl", "no_implication"} (the rule prompt is
    chosen by the caller). Defaults are those of configs.json."""
    K, MAX_CLAUSES = max_body_literals, max_clauses
    fol2nl = "no_fol2nl" not in ablation
    implication_form = "no_implication" not in ablation
    ex_id = ex.get("id") or ex.get("example_id")
    premises_nl = ex.get("premises", ex.get("revised_premises"))
    premises_fol = ex.get("premises_fol", ex.get("revised_premises_fol"))
    conclusion_nl = ex.get("conclusion", "")
    conclusion_fol = ex.get("conclusion_fol", "")
    label = (ex.get("label") or "").strip()

    kb = normalize_list(premises_fol)
    query = conclusion_fol.strip()
    context_nl = "\n".join(normalize_list(premises_nl))
    context_fol = "\n".join(kb)

    print("\n" + "=" * 70)
    print(f"EXAMPLE {ex_id}  (label={label})")
    print(f"  query: {query}")
    print("=" * 70)

    try:
        result, trace_Q, trace_notQ = run_resolution(query, kb, max_clauses=MAX_CLAUSES)
        print(f"[resolution] {result}")
        if result != "Uncertain":
            return {"id": ex_id, "premises_fol": premises_fol,
                    "conclusion_fol": conclusion_fol, "label": label,
                    "pred": result,
                    "abduced_rules_fol": None, "abduced_rules_nl": None}, None

        initial_res = judge.zero_shot(context_nl, conclusion_nl)
        print(f"[0-shot] {initial_res}")

        # orientation 1 follows the 0-shot answer (True and Uncertain -> True)
        if initial_res == "False":
            first, second = "False", "True"
            diff1 = lambda: active_clause_diff(trace_notQ, trace_Q)
            diff2 = lambda: active_clause_diff(trace_Q, trace_notQ)
        else:
            first, second = "True", "False"
            diff1 = lambda: active_clause_diff(trace_Q, trace_notQ)
            diff2 = lambda: active_clause_diff(trace_notQ, trace_Q)

        nl_cache = {}
        sk_desc = skolem_descriptions(trace_Q, trace_notQ)

        # rules of up to K body literals; with invention also K+1, ranked
        # last and accepted directly or via an invented P (see gate.py)
        search_max = K + 1 if invent_predicates else K

        def run_orientation(diff, trace_log):
            gate = make_gate(context_nl, context_fol, trace_log, rule_sys,
                             nl_cache=nl_cache, sk_desc=sk_desc,
                             invent_predicates=invent_predicates,
                             invent_min_body=K + 1,
                             fol2nl=fol2nl, implication_form=implication_form)
            return abduce(diff, plausibility=gate,
                          max_body_literals=search_max,
                          allow_direct_fact=allow_facts,
                          direct_body_literals=K if invent_predicates else None,
                          verbose=True)

        pred = "Uncertain"
        diff = diff1()
        print(f"[diff_Q] {sorted(to_readable_fol(c) for c in diff['diff_Q'])}")
        print("[abduction] orientation 1")
        trace_log, trace_log2 = [], None
        res = run_orientation(diff, trace_log)
        if res["success"]:
            pred = first
        else:
            print("[abduction] orientation 2 (retry)")
            trace_log2 = []
            res = run_orientation(diff2(), trace_log2)
            if res["success"]:
                pred = second

        raw_rules = res.get("abduced_rules_fol", [])
        abduced_fol = [to_readable_fol(r) for r in raw_rules]
        abduced_nl = []
        for raw, rfol in zip(raw_rules, abduced_fol):
            nl = nl_cache.get(rfol)
            if nl is None and not fol2nl:
                nl = rfol
            if nl is None:
                try:
                    nl = judge.fol_to_nl(context_nl, context_fol,
                                         render_for_judge(raw, sk_desc)[0])
                except Exception as e:
                    nl = f"[nl-gen error: {e}]"
            abduced_nl.append(nl)

        # split info of invented rules, keyed by the checked rule FOL
        split_by_fol = {}
        for t in trace_log + (trace_log2 or []):
            if t.get("plausible") and t.get("fol"):
                split_by_fol[t["fol"]] = t
        # in_proof: the rule is used by the proof of the closed gap clause
        # (search.proof_rules); other accepted rules served goals of clauses
        # that never closed
        proof_raw = set(res.get("proof_rules_fol", []))
        abduced_rules = []
        for raw, rfol, rnl in zip(raw_rules, abduced_fol, abduced_nl):
            sp = split_by_fol.get(rfol, {})
            abduced_rules.append({
                "checked_rule_fol": rfol,
                "checked_rule_nl": rnl,
                "invented_predicates": sp.get("invented_predicates", []),
                "split_rule_fol": sp.get("split_premises_fol", []),
                "split_rule_nl": sp.get("split_premises_nl", []),
                "in_proof": raw in proof_raw,
            })

        # one consistency check of the pruned premises: P ∪ H_proof
        # (reported only; the prediction is unchanged)
        h_consistency = None
        if res.get("success"):
            h_consistency = check_consistency(kb_statements(trace_Q), res.get("proof", []),
                                              MAX_CLAUSES)

        print(f"[result] success={res.get('success')} pred={pred}  "
              f"P ∪ H_proof: {h_consistency}")
        for r in abduced_rules:
            print(f"   checked{'' if r['in_proof'] else ' (not in proof)'}: {r['checked_rule_fol']}")
            print(f"        NL: {r['checked_rule_nl']}")
            if r["invented_predicates"]:
                print(f"        invented: {r['invented_predicates']}")
                print(f"        split_fol: {r['split_rule_fol']}")

        out = {
            "id": ex_id,
            "premises_fol": premises_fol,
            "conclusion_fol": conclusion_fol,
            "label": label,
            "initial_res": initial_res,
            "pred": pred,
            "success": res.get("success"),
            "resolved_clause": res.get("resolved_clause"),
            "abduced_rules": abduced_rules,
            "abduced_rules_fol": abduced_fol,
            "abduced_rules_nl": abduced_nl,
            "proof_rules_fol": [r["checked_rule_fol"] for r in abduced_rules if r["in_proof"]],
            "proof_rules_nl": [r["checked_rule_nl"] for r in abduced_rules if r["in_proof"]],
            "h_proof_consistency": h_consistency,
            "remaining_by_clause": res.get("remaining_by_clause"),
            "backbone_trace": [to_readable_fol(e) for e in res.get("backbone_trace", [])],
        }
        log = {"id": ex_id, "abd_checks": trace_log, "abd_checks_retry": trace_log2}
        return out, log

    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        return {"id": ex_id, "label": label, "status": "failed",
                "error_type": type(e).__name__, "error_msg": str(e)}, None
