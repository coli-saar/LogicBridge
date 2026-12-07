"""LLM calls of the pipeline: 0-shot answer, FOL -> NL, rule / fact
plausibility, predicate-invention check."""

import json
from typing import List

from pydantic import BaseModel, Field

from . import prompts
from . import client
from .client import get_response


# ---------------------------------------------------------------- schemas
class ZeroshotOutput(BaseModel):
    answer: str


class NLOutput(BaseModel):
    natural_language: str


class PlausibilityOutput(BaseModel):
    answer: str


class PlausibilityInventOutput(BaseModel):
    """Does some concrete P make both abstract sub-rules hold? If yes, P and
    the instantiated split."""
    answer: str
    invented_predicates: List[str] = Field(default_factory=list)
    split_premises_fol: List[str] = Field(default_factory=list)
    split_premises_nl: List[str] = Field(default_factory=list)


def _is_yes(answer):
    return answer.strip().upper() in ("YES", "TRUE")


# ---------------------------------------------------------------- calls
def zero_shot(context_nl, question):
    """True / False / Uncertain from the main model; picks the side to try first."""
    prompt = prompts.fill(prompts.load(prompts.ZERO_SHOT), CONTEXT=context_nl, QUESTION=question)
    response = get_response("", prompt, schema=ZeroshotOutput)
    answer = ZeroshotOutput.model_validate_json(response.output_text).answer.strip()
    # some models nest the JSON again: answer == '{"answer": "true"}'
    if answer.startswith("{"):
        try:
            answer = str(json.loads(answer).get("answer", answer))
        except (json.JSONDecodeError, AttributeError):
            pass
    return answer.strip().capitalize()


def fol_to_nl(context_nl, context_fol, fol):
    """Readable FOL -> natural language (parse model, with context)."""
    sys_pr = prompts.load(prompts.FOL2NL_SYS)
    prompt = prompts.fill(prompts.load(prompts.FOL2NL_USR),
                          CONTEXT_TEXT=context_nl, CONTEXT_FOL=context_fol, FOL=fol)
    print(sys_pr + prompt)
    response = get_response(sys_pr, prompt, schema=NLOutput, endpoint=client.PARSE)
    return NLOutput.model_validate_json(response.output_text).natural_language


def check_rule(candidate_nl, rule_sys):
    """Is the rule (in NL) necessarily true by commonsense? The judge sees
    the rule only, without the problem context."""
    sys_pr = prompts.load(rule_sys)
    prompt = prompts.fill(prompts.load(prompts.RULE_USR), NL=candidate_nl)
    print(sys_pr + prompt)
    response = get_response(sys_pr, prompt, schema=PlausibilityOutput)
    parsed = PlausibilityOutput.model_validate_json(response.output_text)
    print(parsed.answer)
    return _is_yes(parsed.answer)


def check_fact(context_nl, candidate_nl):
    """Is the bare fact (in NL) a presupposition, true without reasoning from
    the context? Used only with --allow_facts."""
    sys_pr = prompts.load(prompts.FACT_SYS)
    prompt = prompts.fill(prompts.load(prompts.FACT_USR), CONTEXT_TEXT=context_nl, NL=candidate_nl)
    print(sys_pr + prompt)
    response = get_response(sys_pr, prompt, schema=PlausibilityOutput)
    parsed = PlausibilityOutput.model_validate_json(response.output_text)
    print(parsed.answer)
    return _is_yes(parsed.answer)


def check_invent_skeleton(context_nl, skeleton_fol):
    """Given two abstract rules sharing a placeholder P (front → P ;
    P ∧ rear → C), is there a concrete P making both necessarily true?
    Returns (ok, PlausibilityInventOutput)."""
    sys_pr = prompts.load(prompts.INVENT_SYS)
    prompt = prompts.fill(prompts.load(prompts.INVENT_USR),
                          CONTEXT_TEXT=context_nl, SKELETON_FOL=skeleton_fol)
    print(sys_pr + prompt)
    response = get_response(sys_pr, prompt, schema=PlausibilityInventOutput)
    parsed = PlausibilityInventOutput.model_validate_json(response.output_text)
    return _is_yes(parsed.answer), parsed
