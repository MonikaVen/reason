from .base import BenchmarkExample, DatasetAdapter
from .adapters import GSM8KAdapter, Math500Adapter, ProofWriterAdapter

class DatasetRegistry:
    def __init__(self): self.adapters={}
    def register(self,name,factory):
        if name in self.adapters: raise ValueError(f'Duplicate dataset {name}')
        self.adapters[name]=factory
    def create(self,name,config=None): return self.adapters[name](**(config or {}))
    def names(self): return sorted(self.adapters)

def default_dataset_registry():
    r=DatasetRegistry()
    for cls in (GSM8KAdapter,Math500Adapter,ProofWriterAdapter): r.register(cls.name,cls)
    return r
