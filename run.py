"""Unified independent train/evaluate/validate-price/experiment-plan entry."""
import argparse,copy,hashlib,json,os,random,sys
from pathlib import Path
import numpy as np
import torch
from dsls.registry import ALGORITHMS,ABLATIONS,configuration
from dsls.training import Trainer

def source_hashes():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('.').rglob('*.py')) if 'runs' not in p.parts}
def physical_hash(c):
    ignore={'seed','inner_updates','rollout_steps','ppo_epochs','lr','gamma','gae_lambda','clip','entropy','alpha','tau','batch_size','ppo_minibatch','value_scale','value_coef','replay_warmup','sac_actor_lr','sac_critic_lr','leader_rollouts_per_block','require_leader_updates','imitation_rollouts','imitation_epochs'}
    return hashlib.sha256(json.dumps({k:v for k,v in c.items() if k not in ignore},sort_keys=True).encode()).hexdigest()
def data_hashes(c):
    paths=list(c.get('taxi_files',[]))+[c[k] for k in ('dag_template','alibaba_file','rpc_catalog') if c.get(k)]
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','evaluate','tune-fixed','plan','benchmark'])
    p.add_argument('--algorithm',choices=ALGORITHMS,default='dsls');p.add_argument('--config',default='configs/base.json');p.add_argument('--output');p.add_argument('--checkpoint');p.add_argument('--fixed-selection')
    p.add_argument('--scenario',help='Explicit held-out trajectory or sensitivity configuration for evaluation');p.add_argument('--events',action='store_true');p.add_argument('--blocks',type=int,default=1);p.add_argument('--device',default='cpu');p.add_argument('--ablation',choices=ABLATIONS);p.add_argument('--seed',type=int);p.add_argument('--seeds',type=int,nargs='+',default=[900001,900002]);p.add_argument('--training-seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--prices',type=float,nargs='+',default=[.1,.15,.3,.6,1.])
    args=p.parse_args();base=json.loads(Path(args.config).read_text());c=configuration(base,args.algorithm,args.ablation)
    if args.seed is not None:c['seed']=args.seed
    if c['irs_elements']<1 or c['irs_groups']<1 or c['irs_groups']>c['irs_elements']:raise ValueError('IRS group mapping invalid')
    if c['rb']<1 or c['reuse']<1 or c['dt']<=0:raise ValueError('Resource/time config invalid')
    if args.command=='plan':
        from dsls.experiments import specs
        print(json.dumps(dict(specifications=specs(c),algorithms=ALGORITHMS,ablations=ABLATIONS,
          sensitivity=['vehicles','helpers','nodes','edge_probability','irs_elements','blockage','cpu_bs','price'],
          robustness=['held_out_trajectory','mobility','vehicles','DAG topology','blockage_correlation','cross_city_adapter'],
          convergence=['leader_reward','follower_reward','parameter_change','inner_updates','multiple_seeds','unilateral_deviation'],
          note='Interfaces only; no cross-city or equilibrium evidence is asserted'),indent=2));return
    if args.command=='evaluate':
        ck=torch.load(args.checkpoint,map_location=args.device,weights_only=False);tr=ck['trainer']
        if tr.leader:tr.leader.device=args.device
        if not args.scenario and tr.c.get('rpc_catalog'):
            tr.c=copy.deepcopy(tr.c);tr.c['dataset_split']='validation'
        if args.scenario:
            scenario=json.loads(Path(args.scenario).read_text())
            if scenario['irs_groups']!=tr.c['irs_groups']:raise ValueError('Changing phase action dimension requires retraining')
            tr.c=scenario
            if tr.leader:tr.leader.c=scenario
            if tr.follower:tr.follower.c=scenario
        trained=ck['manifest']['config']
        blocks=ck['manifest'].get('training_blocks',0)
        used={trained['seed']} | {trained['seed']+1000+b*100+k for b in range(blocks) for k in range(trained['inner_updates'])} | {trained['seed']+2000+b*100+j for b in range(blocks) for j in range(trained.get('leader_rollouts_per_block',1))}
        used|={trained['seed']+30000+k for k in range(trained.get('imitation_rollouts',0))}
        index_path=Path(args.checkpoint).resolve().parent/'checkpoint_index.json'
        if index_path.exists():
            entry=json.loads(index_path.read_text()).get(Path(args.checkpoint).name,{})
            used|=set(entry.get('training_seeds',[]))
        if used & set(args.seeds):raise ValueError('Test seeds overlap training')
        results=tr.evaluate(args.seeds)
        if args.events:
            from dsls.metrics import execution_record
            for result,seed in zip(results,args.seeds):result['execution']=execution_record(tr.rollout(seed)[0])
        print(json.dumps(dict(manifest=ck['manifest'],evaluation_config=tr.c,evaluation_data_hashes=data_hashes(tr.c),results=results),indent=2));return
    if args.command=='benchmark':
        from dsls.benchmark import benchmark
        print(json.dumps(benchmark(c,args.device),indent=2));return
    if args.output is None:raise ValueError('Explicit new --output run directory required')
    out=Path(args.output).resolve();root=Path(__file__).parent.resolve()
    if not out.is_relative_to(root):raise ValueError('All outputs must stay inside DSLS_V2')
    if out.exists():raise FileExistsError(out)
    if args.command=='tune-fixed':
        if c['seed'] in args.seeds:raise ValueError('Validation must be held out')
        records=[]
        if set(args.training_seeds)&set(args.seeds):raise ValueError('Train/validation seeds overlap')
        for price in args.prices:
            if not c['price_min']<=price<=c['price_max']:raise ValueError('Price outside bounds')
            paired=[]
            for train_seed in args.training_seeds:
                train_cfg=copy.deepcopy(c);train_cfg['seed']=train_seed
                action=[price]+[0.]*c['irs_groups'];tr=Trainer(train_cfg,'ppo_fixedbs',args.device,action)
                if c.get('imitation_rollouts',0):
                    from optimize_core import demos,clone
                    clone(tr,demos(train_cfg,c['imitation_rollouts']),c.get('imitation_epochs',6))
                tr.train(args.blocks)
                if 'dataset_split' in tr.c:tr.c['dataset_split']='validation'
                from dsls.metrics import metrics
                rs=[metrics(tr.rollout(seed,'evaluate')[0]) for seed in args.seeds]
                paired.append(dict(training_seed=train_seed,results=rs))
            score=float(np.mean([x['bs_utility'] for row in paired for x in row['results']]))
            records.append(dict(price=price,bs_utility=score,paired=paired))
        best=max(records,key=lambda x:(x['bs_utility'],-x['price']));out.mkdir(parents=True)
        selection=dict(physical_hash=physical_hash(c),action=[best['price']]+[0.]*c['irs_groups'],validation_seeds=args.seeds,training_seeds=args.training_seeds,candidates=records,criterion='maximum mean BS net utility on common physical validation horizon; ties lower price; fixed zero IRS phases',source_hashes=source_hashes())
        (out/'selection.json').write_text(json.dumps(selection,indent=2));print(json.dumps(dict(selection=str(out/'selection.json'),chosen=best['price'])));return
    fixed=None
    if args.algorithm=='ppo_fixedbs':
        selection=json.loads(Path(args.fixed_selection).read_text())
        if selection['physical_hash']!=physical_hash(c):raise ValueError('Validation physical config mismatch')
        if set(selection['validation_seeds'])&set(args.seeds):raise ValueError('Validation/test seeds overlap')
        fixed=selection['action']
    tr=Trainer(c,args.algorithm,args.device,fixed)
    imitation=None
    if c.get('imitation_rollouts',0) and tr.follower is not None:
        from optimize_core import demos,clone
        imitation=clone(tr,demos(c,c['imitation_rollouts']),c.get('imitation_epochs',6))
    tr.train(args.blocks)
    manifest=dict(algorithm=args.algorithm,config=c,physical_hash=physical_hash(c),source_hashes=source_hashes(),data_hashes=data_hashes(c),command=sys.argv,
                  torch=torch.__version__,device=args.device,seed=c['seed'],training_seeds='base+1000+block*100+inner; base+2000+block',
                  imitation=imitation,fixed_selection=args.fixed_selection,training_blocks=args.blocks,role='small validation run unless separately authorized')
    out.mkdir(parents=True);tr.save(out/'model.pt',manifest)
    (out/'run.json').write_text(json.dumps(dict(manifest=manifest,history=tr.history),indent=2))
    print(json.dumps(dict(output=str(out),history=tr.history),indent=2))
if __name__=='__main__':main()
