# LogicBridge

Code for the paper **"LogicBridge: Bridging Hidden Premise Gaps in Logical Reasoning via Neuro-Symbolic Abduction"** (EACL 2026).


## Installation

```bash
git clone https://github.com/coli-saar/LogicBridge.git
cd LogicBridge
pip install -r requirements.txt        # openai, pydantic, ply, tqdm (Python ≥ 3.9)
```

To serve gpt-oss-20b (the FOL→NL translator) or other local models, install [vLLM](https://github.com/vllm-project/vllm) separately on a GPU machine (`pip install vllm`).

## Data

Pick a dataset with `--dataset`:

| `--dataset` | file | examples | labels |
|---|---|---|---|
| `clutrr` | [`data/clutrr/clutrr_23hop.jsonl`](data/clutrr/clutrr_23hop.jsonl) | 1,752 | True / False (2- and 3-hop kinship) |
| `breakfolio` | [`data/breakfolio/breakfolio_gold.jsonl`](data/breakfolio/breakfolio_gold.jsonl) | 492 | True / False / Uncertain |

Each line holds the NL and FOL premises (`premises` / `premises_fol`), the conclusion (`conclusion` / `conclusion_fol`), the gold `label` and an `id`. In BreakFOLIO, `hidden_inference` / `hidden_inference_fol` is the premise that was removed. It is only kept for analysis; the pipeline never reads it.

To run on your own data, pass `--input_file your_data.jsonl` instead of `--dataset`, with the same fields.

## Quick start

Candidate rules are translated from FOL into natural language by a fixed model, gpt-oss-20b, which by default is expected at `http://localhost:8001/v1`. Start it first, e.g. with [vLLM](https://github.com/vllm-project/vllm):

```bash
vllm serve openai/gpt-oss-20b --port 8001
```

Using the OpenAI API for the main model:

```bash
export OPENAI_API_KEY=sk-...

python -m logicbridge.run --dataset clutrr --model gpt-4o
python -m logicbridge.run --dataset breakfolio --model gpt-4o
python -m logicbridge.evaluate outputs/clutrr_gpt-4o.jsonl
```

Results go to `outputs/<dataset>_<model>[_<ablation>].jsonl`, and the per-candidate judgments go to the same name with `_abduction` appended. To choose other paths, use `--output_file` / `--abduction_log`.

Using a local main model, served with vLLM or any other OpenAI-compatible server:

```bash
vllm serve Qwen/Qwen3-8B --port 8000

python -m logicbridge.run --dataset clutrr --model Qwen/Qwen3-8B --base_url http://localhost:8000/v1
```

## Models

LogicBridge calls two models: the main model, which is the LLM being evaluated, and a fixed translation (parse) model.

| role | used for | CLI flag | environment variable | default |
|---|---|---|---|---|
| main model | 0-shot answer, all plausibility judgments | `--model` | `LLM_MODEL` | `gpt-4o` |
| | endpoint | `--base_url` | `LLM_BASE_URL` | OpenAI API |
| | API key | – | `LLM_API_KEY`, else `OPENAI_API_KEY` | `EMPTY` |
| parse model | translating candidate FOL rules to natural language | `--parse_model` | `PARSE_MODEL` | `openai/gpt-oss-20b` |
| | endpoint | `--parse_base_url` | `PARSE_BASE_URL` | `http://localhost:8001/v1` (another parse model: main endpoint) |
| | API key | – | `PARSE_API_KEY` | `EMPTY` (another parse model: main key) |

CLI flags override environment variables. API keys are read only from the environment.

All models are run with `temperature=0`.

Retries use exponential backoff, set by `LLM_MAX_RETRIES` (default 5) and `LLM_RETRY_BASE_DELAY` (default 2 s).

## Dataset settings

The settings for each dataset are fixed in [`configs.json`](configs.json). With `--input_file`, the `breakfolio` settings are used.

| key | `clutrr` | `breakfolio` | |
|---|---|---|---|
| `data` | `data/clutrr/clutrr_23hop.jsonl` | `data/breakfolio/breakfolio_gold.jsonl` | input file |
| `rule_prompt` | `rule_check_3shot_kinship_sys.txt` | `rule_check_3shot_general_sys.txt` | 3-shot rule check, with examples from the dataset's domain |
| `max_body_literals` | 2 | 2 | longest rule body judged directly (K). With invention, rules of K+1 literals are also checked |
| `invent_predicates` | `true` | `true` | predicate invention for rules of K+1 literals |
| `allow_facts` | `false` | `false` | bare facts as assumptions |
| `max_clauses` | 3000 | 3000 | clause budget per refutation |

## Options

| flag | |
|---|---|
| `--dataset` / `--input_file` | bundled dataset, or your own file |
| `--model`, `--base_url`, `--parse_model`, `--parse_base_url` | see [Models](#models) |
| `--no_invent_predicates` | turn predicate invention off. With invention, a rejected 3-literal rule may still be accepted by splitting it through a new predicate P, `(A ∧ B) → P` and `P ∧ C → T`, if both short rules pass the check |
| `--allow_facts` | turn bare facts on. Bare facts (`g` instead of `b → g`) are tried before rules and judged by a separate fact check |
| `--ablation` | one or more of `no_fol2nl` (the judge sees the FOL instead of its NL translation), `no_implication` (rules are rewritten in clausal form `¬A ∨ ¬B ∨ C` before translation), `zero_shot_rule` (0-shot rule-check prompt instead of the 3-shot one) |
| `--output_file`, `--abduction_log` | override the default output paths |

## Code layout

```
configs.json            per-dataset settings
data/
├── clutrr/clutrr_23hop.jsonl
└── breakfolio/breakfolio_gold.jsonl
logicbridge/
├── run.py              CLI: dataset / model / ablation selection
├── pipeline.py         one example end to end
├── gate.py             LLM plausibility gate (rule check, predicate invention)
├── evaluate.py         accuracy of an output file
├── logic/              symbolic engine
│   ├── formula.py      FOL AST
│   ├── parser.py       FOL string → AST (PLY)
│   ├── cnf.py          CNF conversion, Skolemization
│   ├── clause.py       unification, clauses
│   └── resolution.py   set-of-support resolution refutation
├── abduction/
│   ├── diff.py         gap clauses (active clauses of the ¬C run minus those of the C run)
│   ├── search.py       multi-step abductive search
│   ├── render.py       internal clauses → readable FOL for the judge
│   └── consistency.py  consistency check of premises ∪ abduced rules
├── llm/
│   ├── client.py       OpenAI-compatible clients, model configuration
│   ├── judge.py        all LLM calls + output schemas
│   └── prompts.py      prompt loading
└── prompts/            prompt templates
```

## License

The code is released under the [MIT License](LICENSE). Datasets used in the paper keep their original licenses.
