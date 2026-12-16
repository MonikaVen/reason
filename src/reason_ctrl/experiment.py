"""Run paired evaluations. All attempted episodes remain in denominators."""
import json, hashlib, platform, statistics, csv, random
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone
from .core import ExecutionBudget
from .executor import ReasoningExecutor
from .datasets import default_dataset_registry
from .models import OllamaAdapter, VLLMAdapter, list_served_models
from .evaluation import evaluate


def model_from_config(cfg):
    opts=dict(cfg); backend=opts.pop('backend'); opts.pop('name',None)
    return {'ollama':OllamaAdapter,'vllm':VLLMAdapter}[backend](**opts)

def resolve_vllm_models(models, list_models=list_served_models):
    """Replace a vLLM entry whose model is omitted or 'auto' with every id the server is serving."""
    resolved=[]
    for cfg in models:
        model=str(cfg.get('model') or 'auto').strip() or 'auto'
        if cfg.get('backend')!='vllm' or model!='auto':
            resolved.append(dict(cfg)); continue
        base=cfg.get('base_url','http://127.0.0.1:8000/v1')
        try: ids=list_models(base)
        except Exception as error:
            raise ValueError(f'Could not list models from vLLM at {base}') from error
        if not ids: raise ValueError(f'vLLM at {base} is not serving any models')
        for model_id in ids:
            item=dict(cfg); item['model']=model_id
            item['name']=cfg.get('name') if len(ids)==1 and cfg.get('name') else model_id
            resolved.append(item)
    return resolved

def write_json(path,obj): Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

async def run_experiment(config,out_dir,model_factory=model_from_config,dataset_registry=None):
    config={**config,'models':resolve_vllm_models(config['models'])}
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    if (out/'episodes.jsonl').exists(): raise FileExistsError('Choose a new output directory to avoid mixing experiments')
    registry=dataset_registry or default_dataset_registry(); executor=ReasoningExecutor()
    sets=[]; manifests=[]; sample_seed=config.get('sample_seed',42)
    for spec in config['datasets']:
        adapter=registry.create(spec['name'],spec.get('config')); split=spec.get('split','test')
        examples=adapter.load(split,spec.get('limit'),sample_seed)
        if not examples: raise ValueError(f'Empty dataset {spec["name"]}')
        ids=[e.task.task_id for e in examples]
        if len(set(ids))!=len(ids): raise ValueError('Duplicate task IDs')
        manifest={**adapter.manifest(),'split':split,'sample_seed':sample_seed,'task_ids':ids,
                  'task_set_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
        manifests.append(manifest); sets.append((spec.get('label',spec['name']),examples))
    write_json(out/'manifest.json',{'config':config,'datasets':manifests,'python':platform.python_version(),
        'created_utc':datetime.now(timezone.utc).isoformat(),'library_version':'0.1.0'})
    techniques=config['techniques']; budgets=config.get('budgets',[{}]); seeds=config.get('seeds',[42])
    for key,vals in [('models',config['models']),('techniques',techniques),('datasets',sets),('budgets',budgets),('seeds',seeds)]:
        if not vals: raise ValueError(f'No {key}')
    rows=[]
    with (out/'episodes.jsonl').open('w',encoding='utf-8') as stream, (out/'trajectories.jsonl').open('w',encoding='utf-8') as traces:
        for model_cfg in config['models']:
            model=model_factory(model_cfg); model_name=model_cfg.get('name',model_cfg.get('model','model'))
            for dataset,examples in sets:
                for budget_idx,budget_cfg in enumerate(budgets):
                    opts=dict(budget_cfg); budget_name=opts.pop('name',f'budget_{budget_idx}'); budget=ExecutionBudget(**opts)
                    for tech in techniques:
                        for seed in seeds:
                            for example in examples:
                                result=await executor.execute(example.task,tech['name'],tech.get('config'),model=model,budget=budget,seed=seed)
                                grading=evaluate(example.task.task_type,example.grading_reference,result.final_answer)
                                row=dict(run_id=len(rows),dataset=dataset,model=model_name,technique=tech.get('label',tech['name']),
                                    budget=budget_name,seed=seed,task_id=example.task.task_id,status=result.status,termination_reason=result.termination_reason,
                                    answer=result.final_answer,reference=example.grading_reference,correct=grading.correct,grading_method=grading.method,
                                    grading_error=grading.error,iterations=result.iterations,elapsed_seconds=result.elapsed_seconds,**result.usage)
                                stream.write(json.dumps(row,ensure_ascii=False)+'\n'); stream.flush(); rows.append(row)
                                traces.write(json.dumps({'run_id':row['run_id'],'events':result.trajectory,'artifacts':result.artifacts},ensure_ascii=False)+'\n'); traces.flush()
    summary=summarize(rows); write_json(out/'summary.json',summary)
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    return summary

def summarize(rows):
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in ('dataset','model','budget','technique')),[]).append(r)
    output=[]
    for keys,rs in groups.items():
        n=len(rs); correct=sum(r['correct'] is True for r in rs); ungraded=sum(r['correct'] is None for r in rs)
        # Cluster bootstrap on task IDs, grouping repeated seeds per task.
        by_task={}
        for r in rs: by_task.setdefault(r['task_id'],[]).append(float(r['correct'] is True))
        vals=[statistics.mean(v) for v in by_task.values()]; rng=random.Random(42)
        draws=sorted(statistics.mean(rng.choices(vals,k=len(vals))) for _ in range(500))
        output.append(dict(zip(('dataset','model','budget','technique'),keys),episodes=n,correct=correct,ungraded=ungraded,
            accuracy=correct/n,accuracy_upper_bound=(correct+ungraded)/n,ci_low=draws[12],ci_high=draws[487],
            completion_rate=sum(r['status']=='completed' for r in rs)/n,mean_input_tokens=statistics.mean(r['input_tokens'] for r in rs),
            mean_output_tokens=statistics.mean(r['output_tokens'] for r in rs),mean_llm_calls=statistics.mean(r['llm_calls'] for r in rs),
            mean_iterations=statistics.mean(r['iterations'] for r in rs),mean_seconds=statistics.mean(r['elapsed_seconds'] for r in rs)))
    return output
