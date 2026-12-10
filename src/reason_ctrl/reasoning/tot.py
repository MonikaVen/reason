"""RT-03: explicit search tree with model-generated successors and separate judge.
General text tasks have semantic (judge-estimated) validity, not symbolic legality.
"""
import json, math
from .base import BaseTechnique, json_object, task_prompt
from ..core import StepResult, InvalidOutput

class TreeOfThoughts(BaseTechnique):
    name='tree_of_thought'
    def __init__(self,branching_factor=3,beam_width=3,max_depth=4,max_expansions=20,
                 strategy='beam',min_score=0.2,stop_score=None,max_tokens=768,
                 judge_tokens=256,evaluation_samples=1,temperature=0.7):
        if strategy not in {'beam','bfs','dfs'} or min(branching_factor,beam_width,max_depth,max_expansions,max_tokens,judge_tokens,evaluation_samples)<1:
            raise ValueError('Invalid ToT configuration')
        if not 0<=min_score<=1 or (stop_score is not None and not 0<=stop_score<=1): raise ValueError('Invalid score threshold')
        self.branching_factor=branching_factor; self.beam_width=beam_width; self.max_depth=max_depth
        self.max_expansions=max_expansions; self.strategy=strategy; self.min_score=min_score
        self.stop_score=stop_score; self.max_tokens=max_tokens; self.judge_tokens=judge_tokens
        self.evaluation_samples=evaluation_samples; self.temperature=temperature
    async def initialize(self,task,context):
        state=await super().initialize(task,context)
        root={'id':0,'parent':None,'depth':0,'thought':'','answer':None,'terminal':False,'score':1.0,'valid':True,'status':'frontier'}
        state.technique_state={'nodes':[root],'frontier':[0],'next_layer':[],'solutions':[], 'expansions':0}
        return state
    def _path(self,nodes,node):
        path=[]
        while node['parent'] is not None:
            path.append(node['thought']); node=nodes[node['parent']]
        return list(reversed(path))
    def _best(self,s):
        return max((s['nodes'][i] for i in s['solutions']),key=lambda n:(n['score'],-n['depth'],-n['id']),default=None)
    def _close(self,state,reason):
        s=state.technique_state; best=self._best(s)
        if best:
            state.current_answer=best['answer']; s['selected_node']=best['id']; self.finish(state,'completed',reason)
        else:
            # Keep valid provisional candidates, but never label them completed.
            partial=max((n for n in s['nodes'] if n['valid'] and n['score']>=self.min_score and n['answer']),key=lambda n:n['score'],default=None)
            state.current_answer=partial['answer'] if partial else None
            if partial: s['selected_node']=partial['id']
            self.finish(state,'partial' if partial else 'no_solution',reason)
    async def step(self,state,context):
        s=state.technique_state; nodes=s['nodes']
        if not s['frontier'] and self.strategy=='beam' and s['next_layer']:
            ranked=sorted(s['next_layer'],key=lambda i:(-nodes[i]['score'],i))
            s['frontier']=ranked[:self.beam_width]
            for i in ranked[self.beam_width:]: nodes[i]['status']='beam_pruned'; context.emit('tot_prune',node=i,reason='beam_width')
            s['next_layer']=[]
        if not s['frontier'] or s['expansions']>=self.max_expansions:
            self._close(state,'search exhausted' if not s['frontier'] else 'expansion limit'); return StepResult(state,True)
        parent=nodes[s['frontier'].pop(0)]; parent['status']='expanded'; s['expansions']+=1
        prefix=self._path(nodes,parent)
        prompt=task_prompt(state.task)+'\nCurrent reasoning path:\n'+json.dumps(prefix,ensure_ascii=False)
        prompt+=f'\nPropose up to {self.branching_factor} distinct next reasoning steps (alternative branches, not sequential steps). Return JSON {{"branches":[{{"thought":"...","answer":null,"terminal":false}}]}}. A terminal branch must have a string answer.'
        if parent['depth']+1>=self.max_depth: prompt+=' Last search depth: propose completed solutions where possible.'
        try: d=json_object(await context.call(prompt,purpose='tot_expand',max_tokens=self.max_tokens,temperature=self.temperature,json_mode=True))
        except InvalidOutput:
            parent['status']='invalid_expansion'; context.emit('tot_invalid_expansion',node=parent['id']); return StepResult(state)
        branches=d.get('branches')
        if not isinstance(branches,list):
            parent['status']='invalid_expansion'; context.emit('tot_invalid_expansion',node=parent['id']); return StepResult(state)
        context.emit('tot_expand',parent=parent['id'],proposed=len(branches),depth=parent['depth'])
        children=[]; seen=set()
        for branch in branches[:self.branching_factor]:
            if not isinstance(branch,dict) or not isinstance(branch.get('thought'),str) or not branch['thought'].strip() or type(branch.get('terminal')) is not bool or not (branch.get('answer') is None or isinstance(branch['answer'],str)) or (branch['terminal'] and not (branch.get('answer') or '').strip()):
                context.emit('tot_invalid_branch',parent=parent['id']); continue
            thought=branch['thought'].strip(); key=' '.join(thought.casefold().split())
            if key in seen or key in {' '.join(t.casefold().split()) for t in prefix}: continue
            seen.add(key)
            node={'id':len(nodes),'parent':parent['id'],'depth':parent['depth']+1,'thought':thought,
                'answer':(branch.get('answer') or '').strip() or None,'terminal':branch['terminal'],
                'score':0.0,'valid':False,'status':'pending_evaluation','judge_votes':[]}
            nodes.append(node)
            judge=task_prompt(state.task)+'\nEvaluate this candidate reasoning path independently for logical correctness and progress. No reference answer is available.\n'+json.dumps({'path':prefix+[thought],'candidate_answer':node['answer'],'terminal':node['terminal']},ensure_ascii=False)
            judge+='\nReturn JSON {"valid":true,"score":0.0,"reason":"..."}. score must be 0 to 1; valid=false for a demonstrably invalid path. For terminal candidates assess final-answer correctness.'
            votes=[]
            for _ in range(self.evaluation_samples):
                try:
                    v=json_object(await context.call(judge,purpose='tot_evaluate',max_tokens=self.judge_tokens,temperature=0.0,json_mode=True))
                    if type(v.get('valid')) is not bool or type(v.get('score')) not in (int,float) or not math.isfinite(v['score']) or not 0<=v['score']<=1: raise InvalidOutput('Invalid judge score')
                    votes.append(v)
                except InvalidOutput:
                    context.emit('tot_invalid_judge',node=node['id'])
            node['judge_votes']=votes
            node['valid']=len(votes)==self.evaluation_samples and sum(v['valid'] for v in votes)>len(votes)/2
            node['score']=sum(v['score'] if v['valid'] else 0 for v in votes)/self.evaluation_samples
            context.emit('tot_evaluate',node=node['id'],score=node['score'],valid=node['valid'],terminal=node['terminal'])
            if not node['valid'] or node['score']<self.min_score:
                node['status']='pruned'; continue
            if node['terminal']:
                node['status']='solution'; s['solutions'].append(node['id']); state.candidates.append({'node':node['id'],'answer':node['answer'],'score':node['score']})
                state.current_answer=self._best(s)['answer']
            elif node['depth']>=self.max_depth: node['status']='depth_limit'
            else: node['status']='frontier'; children.append(node['id'])
        children.sort(key=lambda i:(-nodes[i]['score'],i))
        if self.strategy=='beam': s['next_layer'].extend(children)
        elif self.strategy=='dfs': s['frontier']=children+s['frontier']
        else: s['frontier'].extend(children)
        best=self._best(s)
        if best and self.stop_score is not None and best['score']>=self.stop_score: self._close(state,'judge score threshold')
        elif s['expansions']>=self.max_expansions or not (s['frontier'] or s['next_layer']): self._close(state,'expansion limit' if s['expansions']>=self.max_expansions else 'search exhausted')
        return StepResult(state,self.is_finished(state))
