import json, re
from dataclasses import asdict
from ..core import ReasoningState, ReasoningResult, InvalidOutput


def boxed(text):
    """Extract last balanced LaTeX boxed expression (including nested braces)."""
    matches = list(re.finditer(r'\\boxed\s*\{', text))
    for match in reversed(matches):
        start = match.end(); depth = 1
        for i in range(start,len(text)):
            if text[i]=='{' and (i==0 or text[i-1]!='\\'): depth+=1
            elif text[i]=='}' and (i==0 or text[i-1]!='\\'): depth-=1
            if depth==0: return text[start:i].strip()
    return None


def extract_answer(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    if '<think>' in text: return None
    matches = re.findall(r'(?im)^\s*(?:\*\*)?(?:FINAL ANSWER|ANSWER)\s*:\s*(?:\*\*)?\s*(.+?)\s*$',text)
    if matches:
        value=matches[-1].strip().strip('*')
        return boxed(value) or value or None
    b=boxed(text)
    if b is not None: return b
    if '\n' not in text and len(text)<=180: return text or None
    return None


def json_object(text):
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        text=re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I)
    try: result=json.loads(text)
    except (ValueError,TypeError) as e: raise InvalidOutput('Invalid JSON response') from e
    if not isinstance(result,dict): raise InvalidOutput('Expected JSON object')
    return result


def task_prompt(task):
    return f'TASK:\n{task.prompt}'

class BaseTechnique:
    required_capabilities = frozenset({'text_generation'})
    async def initialize(self,task,context): return ReasoningState(task)
    def is_finished(self,state): return state.status != 'running'
    def finalize(self,state,context):
        return ReasoningResult(state.task.task_id,self.name,state.current_answer,state.status,
            state.termination_reason,state.iteration,asdict(context.usage),context.elapsed,
            context.events,{'technique_state':state.technique_state,'candidates':state.candidates})
    @staticmethod
    def finish(state,status,reason):
        state.status=status; state.termination_reason=reason
