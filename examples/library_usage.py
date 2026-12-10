import asyncio
from reason_ctrl import ReasoningTask, ReasoningExecutor, OllamaAdapter, ExecutionBudget

async def main():
    task=ReasoningTask('example-1','custom','A shop has 12 boxes of 4 items. How many items?', 'numeric')
    result=await ReasoningExecutor().execute(task,'tree_of_thought',{'branching_factor':2,'max_depth':3},
        model=OllamaAdapter('llama3.1:8b'),budget=ExecutionBudget())
    print(result.final_answer,result.status,result.usage)

if __name__=='__main__': asyncio.run(main())
