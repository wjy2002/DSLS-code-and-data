import time,copy
import torch
from .env import Environment
from .networks import observation,Policy
from .learning import SAC

def benchmark(c,device):
    env=Environment(c);env.set_leader([c['price_max']]+[0]*c['irs_groups']);t=env.placeable()[0]
    policy=Policy(c['gnn']).to(device);sac=SAC(c,device)
    def measure(fn):
        samples=[]
        for _ in range(10):
            if device.startswith('cuda'):torch.cuda.synchronize()
            start=time.perf_counter();fn()
            if device.startswith('cuda'):torch.cuda.synchronize()
            samples.append((time.perf_counter()-start)*1000)
        return sum(samples[2:])/8
    o=observation(env,t.owner,t);h=policy.encode(o)[o['index']].detach();cand=torch.as_tensor(o['candidates'],device=device);state=torch.as_tensor(env.leader_state(),device=device).unsqueeze(0)
    def project():
        e=copy.deepcopy(env);return e.place(t.id,'B')
    def complete():
        e=copy.deepcopy(env);_,action=sac.action(e.leader_state());e.set_leader(action)
        while e.placeable():
            task=e.placeable()[0];ob=observation(e,task.owner,task);a=int(policy.distribution(ob).probs.argmax());e.place(task.id,ob['nodes'][a])
    with torch.no_grad():
        return dict(gnn_ms=measure(lambda:policy.encode(o)),ppo_score_ms=measure(lambda:policy.score(torch.cat([h.expand(len(cand),-1),cand],-1))),
                    sac_actor_ms=measure(lambda:sac.actor(state)),candidate_ms=measure(lambda:env.candidates(t)),
                    projection_with_clone_ms=measure(project),complete_decision_with_clone_ms=measure(complete),
                    note='2 warmup iterations excluded; synchronized device; clone overhead included where named; one scenario, not a scaling claim')
