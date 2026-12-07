"""Prompt templates, read from logicbridge/prompts/ (override the folder with
LOGICBRIDGE_PROMPT_DIR). Placeholders are written {{KEY}}."""

import os
import threading

PROMPT_DIR = os.environ.get(
    "LOGICBRIDGE_PROMPT_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts"))

ZERO_SHOT = "zero_shot.txt"                         # picks the side to try first
FOL2NL_SYS, FOL2NL_USR = "fol2nl_sys.txt", "fol2nl_usr.txt"     # FOL -> natural language
INVENT_SYS, INVENT_USR = "invent_sys.txt", "invent_usr.txt"     # predicate invention
FACT_SYS, FACT_USR = "fact_check_sys.txt", "fact_check_usr.txt"   # bare facts (--allow_facts)
RULE_USR = "rule_check_usr.txt"                     # rule plausibility, user prompt
RULE_SYS = {"0shot": "rule_check_sys.txt"}         # ablation zero_shot_rule; 3-shot prompts: configs.json

_cache = {}
_lock = threading.Lock()


def load(name_or_path):
    """Template by file name (in PROMPT_DIR) or by path."""
    path = name_or_path if os.path.sep in name_or_path else os.path.join(PROMPT_DIR, name_or_path)
    if path not in _cache:
        with _lock:
            if path not in _cache:
                with open(path, "r", encoding="utf-8") as f:
                    _cache[path] = f.read()
    return _cache[path]


def fill(template, **kwargs):
    """Replace {{KEY}} placeholders."""
    for k, v in kwargs.items():
        template = template.replace(f"{{{{{k}}}}}", v)
    return template
