"""Offline final answer grading; never exposed to a reasoning technique."""
import re, math
from fractions import Fraction
from dataclasses import dataclass
from .reasoning.base import boxed

@dataclass(frozen=True)
class EvaluationResult:
    correct: bool | None
    method: str
    error: str | None=None

def normalize(text):
    text=str(text).strip(); text=boxed(text) or text
    return re.sub(r'\s+','',text.replace('$','').replace('\\left','').replace('\\right','')).rstrip('.')

def numeric(text):
    t=normalize(text).replace(',','')
    # Support simple LaTeX integer fractions, decimals and fractions. No eval().
    t=re.sub(r'^(-?)\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}$',r'\1\2/\3',t)
    if t.endswith('%'): return Fraction(t[:-1])/100
    return Fraction(t)

def evaluate(task_type,reference,answer):
    if answer is None or not str(answer).strip(): return EvaluationResult(False,'missing_answer')
    if task_type=='numeric':
        try: return EvaluationResult(numeric(reference)==numeric(answer),'exact_rational')
        except (ValueError,ZeroDivisionError): return EvaluationResult(False,'numeric_parse_failure')
    if task_type=='logic':
        return EvaluationResult(normalize(reference).lower()==normalize(answer).lower(),'label_exact')
    if task_type=='math':
        if normalize(reference)==normalize(answer): return EvaluationResult(True,'normalized_exact')
        try:
            from math_verify import parse, verify
            from math_verify import LatexExtractionConfig, ExprExtractionConfig
        except ImportError: return EvaluationResult(None,'math_verify_unavailable','Install --extra math for symbolic equivalence')
        try:
            cfg=[LatexExtractionConfig(),ExprExtractionConfig()]
            g=parse(r'\boxed{'+str(reference)+'}',extraction_config=cfg)
            p=parse(r'\boxed{'+str(answer)+'}',extraction_config=cfg)
            return EvaluationResult(bool(g and p and verify(g,p)),'math_verify')
        except Exception as e: return EvaluationResult(None,'math_verify_error',type(e).__name__)
    return EvaluationResult(normalize(reference)==normalize(answer),'normalized_exact')
