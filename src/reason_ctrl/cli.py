import argparse, asyncio, json
from pathlib import Path
import yaml
from .executor import default_registry
from .datasets import default_dataset_registry
from .experiment import run_experiment

def main(argv=None):
    p=argparse.ArgumentParser(prog='reason-ctrl'); sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('techniques'); sub.add_parser('datasets')
    d=sub.add_parser('download'); d.add_argument('dataset',choices=default_dataset_registry().names()); d.add_argument('--split',default='test'); d.add_argument('--config',default='{}',help='JSON adapter options'); d.add_argument('--limit',type=int)
    r=sub.add_parser('run'); r.add_argument('--config',required=True); r.add_argument('--out',required=True)
    q=sub.add_parser('plot'); q.add_argument('directory')
    args=p.parse_args(argv)
    if args.command=='techniques': print('\n'.join(default_registry().names()))
    elif args.command=='datasets': print('\n'.join(default_dataset_registry().names()))
    elif args.command=='download':
        a=default_dataset_registry().create(args.dataset,json.loads(args.config)); examples=a.load(args.split,args.limit)
        print(json.dumps({**a.manifest(),'imported_examples':len(examples)},indent=2))
    elif args.command=='run':
        config=yaml.safe_load(Path(args.config).read_text(encoding='utf-8')); summary=asyncio.run(run_experiment(config,args.out)); print(json.dumps(summary,indent=2))
    elif args.command=='plot':
        from .plots import plot_results
        plot_results(args.directory)

if __name__=='__main__': main()
