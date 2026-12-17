import numpy as np
from .domain import Task, Application

def generated(cfg):
    rng = np.random.default_rng(cfg['seed'])
    template=None
    if cfg.get('dag_template'):
        import json
        with open(cfg['dag_template']) as f:template=json.load(f)
    elif cfg.get('alibaba_file'):
        from .adapters import alibaba
        template=alibaba(cfg['alibaba_file'],cfg['alibaba_trace_id'])
    catalog=None
    if cfg.get('rpc_catalog'):
        import json
        from pathlib import Path
        cat_path = Path(cfg['rpc_catalog'])
        if not cat_path.is_absolute() and not cat_path.exists():
            cat_path = Path(__file__).resolve().parents[1] / cat_path
        with open(cat_path) as f:catalog=json.load(f)[cfg['dataset_split']]
        if not catalog:raise ValueError('Empty RPC split')
    apps, tasks = {}, {}
    for v in range(cfg['vehicles']):
        for k in range(cfg['apps_per_vehicle']):
            if catalog:template=catalog[int(rng.integers(len(catalog)))]
            aid = f"a{v}:{k}"
            arrival = k * cfg['arrival_interval']
            ids = [f"{aid}:{i}" for i in range(template['nodes'] if template else cfg['nodes'])]
            edge_list=template['edges'] if template else None
            roots=sum(not any(b==i for a,b in edge_list) for i in range(len(ids))) if edge_list is not None else None
            for i, tid in enumerate(ids):
                preds = ({ids[j]:float(cfg.get('total_edge_bits',cfg['edge_bits']*len(template['edges']))/max(1,len(template['edges']))) for j,k in template['edges'] if k==i} if template else {ids[j]:float(cfg['edge_bits']) for j in range(i) if rng.random() < cfg['edge_probability']})
                tasks[tid] = Task(tid, aid, v, float(rng.uniform(cfg['cycles_min'],cfg['cycles_max'])),
                                  float(cfg.get('total_input_bits',cfg['input_bits']*roots)/roots) if roots and not preds else float(cfg['input_bits']) if not preds else 0., preds, float(cfg['output_bits']))
            if cfg['return_output'] or cfg['output_consumer'] != 'execution_node':
                sinks = [tid for tid in ids if not any(tid in tasks[u].preds for u in ids)]
                if cfg.get('total_output_bits') is not None:
                    for tid in sinks:tasks[tid].output_bits=cfg['total_output_bits']/len(sinks)
                out = aid + ':exit'
                tasks[out] = Task(out,aid,v,0.,preds={tid:tasks[tid].output_bits for tid in sinks},virtual=True)
                tasks[out].node = 'L'+str(v) if cfg['return_output'] or cfg['output_consumer']=='local' else 'B'
                tasks[out].status = 'waiting'
                ids.append(out)
            apps[aid] = Application(aid,v,arrival,arrival+cfg['deadline'],ids)
    return apps,tasks
