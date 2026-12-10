"""Import public benchmark data. No gold answers/proofs enter ReasoningTask."""
import json, random, hashlib, zipfile, re, shutil
from pathlib import Path
from urllib.request import urlopen
from .base import BenchmarkExample
from ..core import ReasoningTask


def sample(items,limit,seed):
    if limit is None: return items
    if limit<1: raise ValueError('limit must be positive')
    if limit>=len(items): return items
    return random.Random(seed).sample(items,limit)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def jsonl(path):
    with open(path,encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

class HFAdapter:
    config=None
    def __init__(self,revision='main',cache_dir=None,local_path=None):
        self.revision=revision; self.cache_dir=cache_dir; self.local_path=Path(local_path) if local_path else None
        self.source_info={}
    def rows(self,split):
        if self.local_path:
            self.source_info={'local_path':str(self.local_path),'sha256':sha256(self.local_path)}
            return list(jsonl(self.local_path))
        try:
            from datasets import load_dataset
            from huggingface_hub import HfApi
        except ImportError as e: raise RuntimeError('Install dataset dependencies: uv sync --extra data') from e
        commit=HfApi().dataset_info(self.repo,revision=self.revision).sha
        ds=load_dataset(self.repo,self.config,split=split,revision=commit,cache_dir=self.cache_dir)
        self.source_info={'resolved_revision':commit,'fingerprint':ds._fingerprint,'rows':len(ds)}
        return ds
    def manifest(self):
        return {'dataset':self.name,'repo':self.repo,'requested_revision':self.revision,'config':self.config,**self.source_info}
    def load(self,split='test',limit=None,seed=42):
        if split not in self.splits: raise ValueError(f'{self.name} splits: {self.splits}')
        return sample([self.normalize(row,split,i) for i,row in enumerate(self.rows(split))],limit,seed)

class GSM8KAdapter(HFAdapter):
    name='gsm8k'; repo='openai/gsm8k'; config='main'; splits=('train','test')
    def normalize(self,row,split,index):
        answer=row['answer']
        if '####' not in answer: raise ValueError('GSM8K gold answer missing #### delimiter')
        return BenchmarkExample(ReasoningTask(f'gsm8k:{split}:{index}',self.name,
            row['question']+'\nGive the final numerical answer.', 'numeric'),answer.rsplit('####',1)[1].strip())

class Math500Adapter(HFAdapter):
    name='math500'; repo='HuggingFaceH4/MATH-500'; splits=('test',)
    def normalize(self,row,split,index):
        return BenchmarkExample(ReasoningTask(str(row.get('unique_id') or f'math500:{split}:{index}'),self.name,
            row['problem']+'\nGive the final mathematical expression, using LaTeX where useful.','math',
            metadata={k:row[k] for k in ('subject','level') if k in row}),str(row['answer']))

class ProofWriterAdapter:
    """Original V2020.12.3 release, OWA or CWA. Read ZIP directly (no extraction)."""
    name='proofwriter'; splits=('train','validation','test')
    url='https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip'
    def __init__(self,cache_dir='.cache/reason-ctrl',local_path=None,world='OWA',depth=5,archive_url=None,expected_sha256=None):
        if world not in ('OWA','CWA') or depth not in (0,1,2,3,5): raise ValueError('Invalid ProofWriter world/depth')
        self.cache_dir=Path(cache_dir or '.cache/reason-ctrl'); self.local_path=Path(local_path) if local_path else None
        self.world=world; self.depth=depth; self.archive_url=archive_url or self.url; self.expected_sha256=expected_sha256; self.source_info={}
    def download(self):
        if self.local_path: return self.local_path
        self.cache_dir.mkdir(parents=True,exist_ok=True)
        name='proofwriter-V2020.12.3-'+hashlib.sha256(self.archive_url.encode()).hexdigest()[:10]+'.zip'
        path=self.cache_dir/name
        if not path.exists():
            tmp=path.with_suffix('.part')
            try:
                with urlopen(self.archive_url,timeout=60) as r, tmp.open('wb') as f: shutil.copyfileobj(r,f)
                if self.expected_sha256 and sha256(tmp)!=self.expected_sha256: raise ValueError('ProofWriter checksum mismatch')
                tmp.replace(path)
            finally: tmp.unlink(missing_ok=True)
        return path
    def theories(self,split):
        path=self.download(); digest=sha256(path)
        if self.expected_sha256 and digest!=self.expected_sha256: raise ValueError('ProofWriter checksum mismatch')
        self.source_info={'sha256':digest,'local_path':str(path)}
        if path.suffix=='.jsonl':
            yield from jsonl(path); return
        names={'train':('meta-train.jsonl',),'validation':('meta-dev.jsonl','meta-validation.jsonl'),'test':('meta-test.jsonl',)}[split]
        with zipfile.ZipFile(path) as z:
            candidates=[n for n in z.namelist() if self.world.lower() in [p.lower() for p in n.split('/')] and
                any(re.fullmatch(rf'depth[-_]?{self.depth}',p,re.I) for p in n.split('/')) and n.split('/')[-1] in names]
            if len(candidates)!=1:
                raise ValueError(f'Expected one ProofWriter archive member; found {candidates}. Supply a local meta JSONL if archive layout differs.')
            self.source_info['archive_member']=candidates[0]
            with z.open(candidates[0]) as f:
                for line in f:
                    if line.strip(): yield json.loads(line)
    def normalize(self,row,split,index):
        # Original release stores triples/rules with natural-language text and questions as dicts.
        theory=row.get('theory') or row.get('context')
        if not theory:
            theory=' '.join(v['text'] for field in ('triples','rules') for v in row.get(field,{}).values())
        if not isinstance(theory,str) or not theory.strip(): raise ValueError('Missing ProofWriter theory text')
        questions=row['questions']; entries=questions.items() if isinstance(questions,dict) else enumerate(questions)
        for qid,q in entries:
            label=str(q['answer']).lower()
            if label not in ('true','false','unknown'): raise ValueError(f'Unexpected ProofWriter label {label}')
            if self.world=='CWA' and label=='unknown': raise ValueError('CWA row has unknown label; check source world')
            if self.world=='OWA': rules='True if entailed, False if its explicit negation is entailed, Unknown if neither is entailed.'
            else: rules='True if entailed, False otherwise (closed-world assumption).'
            prompt=f'Use only the given facts and rules. {rules}\nTheory: {theory}\nStatement: {q["text"]}\nReturn the appropriate label.'
            tid=f'proofwriter:{self.world}:d{self.depth}:{split}:{row.get("id",index)}:{qid}'
            yield BenchmarkExample(ReasoningTask(tid,self.name,prompt,'logic',metadata={'world':self.world,'dataset_depth':self.depth}),label)
    def load(self,split='test',limit=None,seed=42):
        if split not in self.splits: raise ValueError(f'ProofWriter splits: {self.splits}')
        return sample([example for i,row in enumerate(self.theories(split)) for example in self.normalize(row,split,i)],limit,seed)
    def manifest(self): return {'dataset':self.name,'release':'V2020.12.3','url':self.archive_url,'world':self.world,'depth':self.depth,**self.source_info}
