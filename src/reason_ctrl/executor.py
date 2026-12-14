from .core import ExecutionContext, ReasoningState, BudgetExceeded, InvalidOutput
from .reasoning import DirectAnswer, ChainOfThought, TreeOfThoughts

class TechniqueRegistry:
    def __init__(self): self._classes={}
    def register(self,name,factory):
        if name in self._classes: raise ValueError(f'Duplicate technique: {name}')
        self._classes[name]=factory
    def create(self,name,config=None): return self._classes[name](**(config or {}))
    def names(self): return sorted(self._classes)

def default_registry():
    r=TechniqueRegistry()
    for cls in (DirectAnswer,ChainOfThought,TreeOfThoughts): r.register(cls.name,cls)
    return r

class ReasoningExecutor:
    def __init__(self,registry=None): self.registry=registry or default_registry()
    async def advance(self,technique,state,context):
        if technique.is_finished(state): return state
        context.check_time()
        if state.iteration>=context.budget.max_iterations: raise BudgetExceeded('iteration limit')
        state.iteration+=1
        result=await technique.step(state,context)
        state=result.state
        if result.terminal and state.status=='running':
            state.status='completed' if state.current_answer else 'no_solution'; state.termination_reason='technique termination'
        context.emit('technique_step',technique=technique.name,iteration=state.iteration,status=state.status,answer=state.current_answer)
        return state
    async def execute(self,task,technique_name,config=None,*,model,budget=None,seed=42):
        technique=self.registry.create(technique_name,config)
        ctx=ExecutionContext(model,budget,seed); state=ReasoningState(task)
        if not technique.required_capabilities<=task.capabilities:
            state.status='unsupported'; state.termination_reason='missing capabilities'; return technique.finalize(state,ctx)
        try:
            state=await technique.initialize(task,ctx)
            while not technique.is_finished(state): state=await self.advance(technique,state,ctx)
        except BudgetExceeded as e: state.status='budget_exhausted'; state.termination_reason=str(e)
        except InvalidOutput as e: state.status='invalid_output'; state.termination_reason=str(e)
        except Exception as e:
            state.status='failed'; state.termination_reason=type(e).__name__+': '+str(e); ctx.emit('execution_error',error=state.termination_reason)
        return technique.finalize(state,ctx)
