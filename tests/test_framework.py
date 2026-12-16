import asyncio, json, zipfile
import pytest
import httpx
from reason_ctrl import *
from reason_ctrl.datasets import GSM8KAdapter, Math500Adapter, ProofWriterAdapter
from reason_ctrl.evaluation import evaluate
from reason_ctrl.reasoning.base import extract_answer
from reason_ctrl.experiment import resolve_vllm_models, run_experiment
from reason_ctrl.models import list_served_models

TASK=ReasoningTask('t','custom','What is 2+2?','numeric')

def run(name,responses,config=None,budget=None,task=TASK):
    model=ScriptedModel(responses)
    r=asyncio.run(ReasoningExecutor().execute(task,name,config,model=model,budget=budget))
    return r,model

def j(**kwargs): return json.dumps(kwargs)
def branch(thought,answer=None,terminal=False): return dict(thought=thought,answer=answer,terminal=terminal)
def judge(score,valid=True): return j(valid=valid,score=score,reason='test evaluator')

def test_direct_one_call():
    r,m=run('direct',['FINAL ANSWER: 4','unexpected'])
    assert r.final_answer=='4' and r.status=='completed' and r.usage['llm_calls']==1
    assert len(m.requests)==1

def test_cot_single():
    r,m=run('chain_of_thought',['Add two pairs.\nFINAL ANSWER: 4'],{'mode':'single'})
    assert r.final_answer=='4' and r.usage['llm_calls']==1

def test_cot_iterative():
    r,m=run('chain_of_thought',[j(thought='Add first two',candidate_answer=None,done=False),j(thought='Sum equals 4',candidate_answer='4',done=True)])
    assert r.status=='completed' and r.iterations==2 and r.final_answer=='4'
    assert 'Add first two' in m.requests[1][0][1]['content']

def test_cot_partial():
    r,_=run('chain_of_thought',[j(thought='Maybe four',candidate_answer='4',done=False)],{'max_steps':1})
    assert r.status=='partial' and r.final_answer=='4'

def test_cot_malformed():
    r,_=run('chain_of_thought',['invalid json'])
    assert r.status=='invalid_output'

def test_cot_terminal_requires_answer():
    r,_=run('chain_of_thought',[j(thought='done',candidate_answer=None,done=True)])
    assert r.status=='invalid_output'

def test_tot_search_prunes_and_explores():
    r,m=run('tree_of_thought',[j(branches=[branch('Bad assumption'),branch('Add two and two')]),judge(.1,False),judge(.8),j(branches=[branch('Four', '4',True)]),judge(.95)],{'branching_factor':2,'max_depth':2})
    assert r.status=='completed' and r.final_answer=='4' and r.usage['llm_calls']==5
    nodes=r.artifacts['technique_state']['nodes']
    assert nodes[1]['status']=='pruned' and nodes[3]['parent']==2
    assert 'Add two and two' in m.requests[3][0][1]['content']
    assert r.artifacts['technique_state']['selected_node']==3

def test_tot_beam_prunes_globally():
    r,_=run('tree_of_thought',[j(branches=[branch('A'),branch('B')]),judge(.7),judge(.9),j(branches=[branch('B solution','4',True)]),judge(.9)],{'beam_width':1,'max_depth':2})
    assert r.final_answer=='4'
    assert r.artifacts['technique_state']['nodes'][1]['status']=='beam_pruned'

@pytest.mark.parametrize('strategy',['bfs','dfs'])
def test_tot_backtracking(strategy):
    r,_=run('tree_of_thought',[j(branches=[branch('A'),branch('B')]),judge(.9),judge(.7),j(branches=[]),j(branches=[branch('B succeeds','4',True)]),judge(.9)],{'strategy':strategy,'max_depth':2})
    assert r.status=='completed' and r.final_answer=='4'

def test_tot_invalid_judge():
    r,_=run('tree_of_thought',[j(branches=[branch('A','4',True)]),j(valid=True,score=2)])
    assert r.status=='no_solution'

def test_tot_depth_limit():
    r,_=run('tree_of_thought',[j(branches=[branch('A','4')]),judge(.9)],{'max_depth':1})
    assert r.status=='partial'

def test_tot_multiple_judge_samples():
    r,_=run('tree_of_thought',[j(branches=[branch('A','4',True)]),judge(.8),judge(.6)],{'evaluation_samples':2})
    assert r.status=='completed' and r.artifacts['technique_state']['nodes'][1]['score']==pytest.approx(.7)

def test_tot_malformed_expansion():
    r,_=run('tree_of_thought',['not json'])
    assert r.status=='no_solution'

def test_call_budget():
    r,_=run('chain_of_thought',[j(thought='a',candidate_answer=None,done=False)],budget=ExecutionBudget(max_llm_calls=1))
    assert r.status=='budget_exhausted' and r.usage['llm_calls']==1

def test_iteration_budget():
    r,_=run('chain_of_thought',[j(thought='a',candidate_answer=None,done=False)],budget=ExecutionBudget(max_iterations=1))
    assert r.status=='budget_exhausted' and r.iterations==1

def test_backend_overshoot():
    r,_=run('direct',[ModelResponse('4',20,200,'stop')],budget=ExecutionBudget(max_output_tokens=10))
    assert r.status=='budget_exhausted' and r.usage['output_tokens']==200

def test_unsupported():
    r,m=run('direct',[],task=ReasoningTask('t','x','x',capabilities=frozenset()))
    assert r.status=='unsupported' and not m.requests

def test_state_resume():
    async def scenario():
        ctx=ExecutionContext(ScriptedModel([j(thought='first',candidate_answer=None,done=False),j(thought='second',candidate_answer='4',done=True)]))
        t=ChainOfThought(); e=ReasoningExecutor(); s=await t.initialize(TASK,ctx)
        s=await e.advance(t,s,ctx); s=ReasoningState.restore(json.loads(json.dumps(s.snapshot())))
        s=await e.advance(t,s,ctx); assert s.current_answer=='4' and s.iteration==2
    asyncio.run(scenario())

def test_answer_extraction():
    assert extract_answer(r'work \boxed{\frac{1}{2}}')==r'\frac{1}{2}'
    assert extract_answer('x\nFINAL ANSWER: 4')=='4'
    assert extract_answer('<think>incomplete') is None

def test_grading():
    assert evaluate('numeric','0.5',r'\frac{1}{2}').correct
    assert not evaluate('numeric','2','wrong').correct
    assert evaluate('logic','unknown','Unknown.').correct
    assert not evaluate('logic','false','true').correct
    assert evaluate('math',r'\frac{1}{2}',r'\boxed{\frac{1}{2}}').correct

GSM={'question':'2+2?','answer':'Private derivation. #### 4'}
MATH={'problem':'2+2?','answer':'4','solution':'PRIVATE SOLUTION','unique_id':'test/1','subject':'Algebra','level':1}
PW={'id':'theory1','triples':{'triple1':{'text':'Bob is red.'}},'rules':{'rule1':{'text':'Red things are warm.'}},'questions':{'Q1':{'text':'Bob is warm.','answer':True,'proofs':'PRIVATE PROOF'},'Q2':{'text':'Bob is tall.','answer':'Unknown'}}}

def make_jsonl(path,row): path.write_text(json.dumps(row)+'\n'); return path

def test_dataset_gsm(tmp_path):
    e=GSM8KAdapter(local_path=make_jsonl(tmp_path/'gsm.jsonl',GSM)).load()[0]
    assert e.grading_reference=='4' and 'Private derivation' not in e.task.prompt

def test_dataset_math(tmp_path):
    e=Math500Adapter(local_path=make_jsonl(tmp_path/'math.jsonl',MATH)).load()[0]
    assert e.grading_reference=='4' and 'PRIVATE' not in e.task.prompt and e.task.metadata['level']==1

def test_dataset_proofwriter(tmp_path):
    p=tmp_path/'pw.zip'
    with zipfile.ZipFile(p,'w') as z: z.writestr('proofwriter-dataset-V2020.12.3/OWA/depth-5/meta-test.jsonl',json.dumps(PW)+'\n')
    a=ProofWriterAdapter(local_path=p); examples=a.load()
    assert [e.grading_reference for e in examples]==['true','unknown']
    assert 'Bob is red.' in examples[0].task.prompt and 'PRIVATE PROOF' not in examples[0].task.prompt
    assert len(a.manifest()['sha256'])==64

def test_dataset_cwa_rejects_unknown(tmp_path):
    with pytest.raises(ValueError): ProofWriterAdapter(local_path=make_jsonl(tmp_path/'pw.jsonl',PW),world='CWA').load()

def test_experiment(tmp_path):
    path=make_jsonl(tmp_path/'gsm.jsonl',GSM)
    cfg={'models':[{'name':'mock'}],'datasets':[{'name':'gsm8k','config':{'local_path':str(path)}}], 'techniques':[{'name':'direct'},{'name':'chain_of_thought','config':{'mode':'single'}}]}
    summary=asyncio.run(run_experiment(cfg,tmp_path/'results',model_factory=lambda c:ScriptedModel(['4','FINAL ANSWER: 4'])))
    assert len(summary)==2 and all(r['accuracy']==1 for r in summary)
    assert len((tmp_path/'results'/'trajectories.jsonl').read_text().splitlines())==2
    with pytest.raises(FileExistsError): asyncio.run(run_experiment(cfg,tmp_path/'results'))

@pytest.mark.parametrize('backend',[OllamaAdapter,VLLMAdapter])
def test_http_adapter(backend):
    def respond(req):
        d=json.loads(req.content)
        assert d['stream'] is False
        if backend is OllamaAdapter:
            assert req.url.path=='/api/chat' and d['options']['num_predict']==20
            return httpx.Response(200,json={'message':{'content':'4'},'prompt_eval_count':11,'eval_count':3})
        assert req.url.path=='/v1/chat/completions' and d['max_tokens']==20
        return httpx.Response(200,json={'choices':[{'message':{'content':'4'},'finish_reason':'stop'}],'usage':{'prompt_tokens':11,'completion_tokens':3}})
    m=backend('test',transport=httpx.MockTransport(respond)); r=asyncio.run(m.generate([{'role':'user','content':'question'}],max_tokens=20,temperature=0,seed=1,json_mode=True))
    assert r.text=='4' and r.input_tokens==11 and r.output_tokens==3

def test_vllm_lists_served_models():
    def respond(req):
        assert req.url.path=='/v1/models'
        return httpx.Response(200,json={'data':[{'id':'Qwen/Qwen2.5-7B-Instruct'},{'id':'Qwen/Qwen2.5-7B-Instruct'},{'id':' '},{'id':'meta-llama/Llama-3.1-8B-Instruct'}]})
    ids=list_served_models('http://127.0.0.1:8000/v1',transport=httpx.MockTransport(respond))
    assert ids==['Qwen/Qwen2.5-7B-Instruct','meta-llama/Llama-3.1-8B-Instruct']
    resolved=resolve_vllm_models([{'backend':'vllm','base_url':'http://127.0.0.1:8000/v1'}],list_models=lambda base: ids)
    assert [item['model'] for item in resolved]==ids
    kept=resolve_vllm_models([{'backend':'vllm','model':'Qwen/Qwen2.5-7B-Instruct','name':'qwen'}],list_models=lambda base: (_ for _ in ()).throw(AssertionError('named model should not be listed')))
    assert kept[0]['name']=='qwen'
