"""LogicBridge runner: resolution + LLM-gated multi-step abduction.

    python -m logicbridge.run --dataset clutrr --model gpt-4o
    python -m logicbridge.run --dataset breakfolio --model gpt-4o --ablation no_fol2nl

Per-dataset settings (data file, rule prompt, rule length, invention, clause
budget) come from configs.json; --no_invent_predicates / --allow_facts
override them. Models / endpoints: the flags below, or environment variables (see
llm/client.py); API keys only from the environment.
"""

import os
import json
import argparse

from tqdm import tqdm

from .llm import prompts, client
from .pipeline import process_example

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "configs.json"), encoding="utf-8") as _f:
    CONFIGS = json.load(_f)             # dataset name -> settings
DATASETS = sorted(CONFIGS)
CUSTOM_DATA_CONFIG = "breakfolio"       # settings used with --input_file (general 3-shot prompt)
ABLATIONS = ("no_fol2nl", "no_implication", "zero_shot_rule")


def load_data(path):
    with open(path, encoding="utf-8") as f:
        if path.lower().endswith(".jsonl"):
            return [json.loads(l) for l in f if l.strip()]
        return json.load(f)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=DATASETS,
                    help="bundled dataset in data/ (or give --input_file)")
    ap.add_argument("--input_file", default=None,
                    help="your own .jsonl / .json file (overrides --dataset)")
    ap.add_argument("--output_file", default=None,
                    help="default: outputs/<dataset>_<model>[_<ablation>].jsonl")
    ap.add_argument("--abduction_log", default=None,
                    help="default: <output_file stem>_abduction.jsonl")
    # models (override LLM_* / PARSE_* environment variables)
    ap.add_argument("--model", default=None,
                    help="main model: 0-shot answer and plausibility judgments")
    ap.add_argument("--base_url", default=None,
                    help="OpenAI-compatible endpoint of the main model "
                         "(e.g. http://localhost:8000/v1); unset = OpenAI API")
    ap.add_argument("--parse_model", default=None,
                    help="FOL -> NL translation model (default: the main model)")
    ap.add_argument("--parse_base_url", default=None,
                    help="endpoint of the parse model (default: the main one)")
    # method
    # override configs.json
    ap.add_argument("--no_invent_predicates", action="store_true",
                    help="turn off predicate invention (on in configs.json)")
    ap.add_argument("--allow_facts", action="store_true",
                    help="also propose bare facts as assumptions, judged by a "
                         "fact check (off in configs.json)")
    ap.add_argument("--ablation", nargs="+", choices=ABLATIONS, default=[],
                    help="no_fol2nl: the judge sees FOL instead of NL; "
                         "no_implication: the judge sees rules in clausal form "
                         "¬A ∨ ¬B ∨ C; zero_shot_rule: 0-shot rule-check prompt "
                         "instead of the 3-shot one")
    return ap.parse_args()


def main():
    args = parse_args()
    main_ep, parse_ep = client.configure(args.model, args.base_url,
                                         args.parse_model, args.parse_base_url)
    if args.input_file is None:
        if args.dataset is None:
            raise SystemExit("give --dataset or --input_file")
        args.input_file = os.path.join(ROOT, CONFIGS[args.dataset]["data"])
    name = args.dataset or os.path.splitext(os.path.basename(args.input_file))[0]

    cfg = dict(CONFIGS[args.dataset or CUSTOM_DATA_CONFIG])
    if args.no_invent_predicates:
        cfg["invent_predicates"] = False
    if args.allow_facts:
        cfg["allow_facts"] = True
    rule_sys = prompts.RULE_SYS["0shot"] if "zero_shot_rule" in args.ablation else cfg["rule_prompt"]

    if args.output_file is None:
        tag = "_".join([name, main_ep.model.rsplit("/", 1)[-1]] + sorted(args.ablation)
                   + ([] if cfg["invent_predicates"] else ["noinv"])
                   + (["facts"] if cfg["allow_facts"] else []))
        args.output_file = os.path.join("outputs", f"{tag}.jsonl")
    if args.abduction_log is None:
        root, ext = os.path.splitext(args.output_file)
        args.abduction_log = f"{root}_abduction{ext}"
    for path in (args.output_file, args.abduction_log):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    print(f"[models] main={main_ep}  parse={parse_ep}")
    client.check_reachable(main_ep, "main")
    if "no_fol2nl" not in args.ablation:              # the translator is used
        client.check_reachable(parse_ep, "parse (FOL -> NL)")
    print(f"[config] data={args.input_file}  rule prompt={rule_sys}  "
          f"K={cfg['max_body_literals']}  invention={cfg['invent_predicates']}  "
          f"facts={cfg['allow_facts']}  max_clauses={cfg['max_clauses']}  ablation={args.ablation or 'none'}")

    data = load_data(args.input_file)
    with open(args.output_file, "w", encoding="utf-8") as fout, \
         open(args.abduction_log, "w", encoding="utf-8") as flog:
        for ex in tqdm(data):
            rec, log = process_example(
                ex, rule_sys, cfg["invent_predicates"], args.ablation, cfg["allow_facts"],
                cfg["max_body_literals"], cfg["max_clauses"])
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if log is not None:
                flog.write(json.dumps(log, ensure_ascii=False) + "\n")
                flog.flush()
    print(f"done -> {args.output_file}")


if __name__ == "__main__":
    main()
