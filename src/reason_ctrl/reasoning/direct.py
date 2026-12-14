from .base import BaseTechnique, extract_answer, task_prompt
from ..core import StepResult

class DirectAnswer(BaseTechnique):
    """RT-01: exactly one generation, no external critique/retry."""
    name='direct'
    def __init__(self,max_tokens=256,temperature=0.0):
        if max_tokens<1: raise ValueError('max_tokens must be positive')
        self.max_tokens,self.temperature=max_tokens,temperature
    async def step(self,state,context):
        text=await context.call(task_prompt(state.task)+'\nReturn only FINAL ANSWER: <answer>.',
            purpose='direct_answer',max_tokens=self.max_tokens,temperature=self.temperature)
        state.current_answer=extract_answer(text)
        state.candidates.append({'answer':state.current_answer,'text':text})
        self.finish(state,'completed' if state.current_answer else 'invalid_output','single model invocation')
        return StepResult(state,True)
