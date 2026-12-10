from .base import BaseTechnique, extract_answer, json_object, task_prompt
from ..core import StepResult, InvalidOutput
import json

class ChainOfThought(BaseTechnique):
    """RT-02: conventional one-call CoT or externally controlled incremental CoT."""
    name='chain_of_thought'
    def __init__(self,mode='iterative',max_steps=5,max_tokens=512,temperature=0.0):
        if mode not in {'single','iterative'} or min(max_steps,max_tokens)<1:
            raise ValueError('Invalid CoT configuration')
        self.mode,self.max_steps,self.max_tokens,self.temperature=mode,max_steps,max_tokens,temperature
    async def initialize(self,task,context):
        state=await super().initialize(task,context); state.technique_state={'steps':[]}; return state
    async def step(self,state,context):
        s=state.technique_state; steps=s['steps']
        if self.mode=='single':
            text=await context.call(task_prompt(state.task)+'\nSolve step by step, then write FINAL ANSWER: <answer> on its own line.',
                purpose='cot_single',max_tokens=self.max_tokens,temperature=self.temperature)
            steps.append({'thought':text}); state.current_answer=extract_answer(text)
            state.candidates.append({'answer':state.current_answer,'step':1})
            self.finish(state,'completed' if state.current_answer else 'invalid_output','single-pass CoT')
            return StepResult(state,True)
        last=len(steps)+1>=self.max_steps
        prompt=task_prompt(state.task)+'\nPrior steps (continue or correct):\n'+json.dumps(steps,ensure_ascii=False)
        prompt+='\nProduce one useful reasoning step. Return JSON {"thought":"...","candidate_answer":null,"done":false}. Set candidate_answer to a string when available, done to true only with a final answer.'
        if last: prompt+=' This is the last step; provide your best final answer and done=true if possible.'
        raw=await context.call(prompt,purpose='cot_step',max_tokens=self.max_tokens,temperature=self.temperature,json_mode=True)
        d=json_object(raw)
        if not isinstance(d.get('thought'),str) or not d['thought'].strip() or type(d.get('done')) is not bool or not (d.get('candidate_answer') is None or isinstance(d.get('candidate_answer'),str)):
            raise InvalidOutput('Malformed CoT step')
        ans=(d.get('candidate_answer') or '').strip() or None
        if d['done'] and not ans: raise InvalidOutput('Terminal CoT step lacks answer')
        steps.append(d); state.candidates.append({'step':len(steps),'answer':ans})
        if ans: state.current_answer=ans
        context.emit('cot_step',step=len(steps),done=d['done'],candidate_answer=ans)
        if d['done']: self.finish(state,'completed','model declared completion')
        elif last: self.finish(state,'partial' if state.current_answer else 'no_solution','CoT step limit')
        return StepResult(state,self.is_finished(state))
