import copy
import math
import numpy as np
from .domain import CPU, Flow, Ledger
from .workload import generated
from .channel import Radio
from .accel_index import resources as resource_index, static as static_index

class Environment:
    def __init__(self,cfg,workload=None):
        self.c=copy.deepcopy(cfg);self.time=0.;self.apps,self.tasks=copy.deepcopy(workload) if workload else generated(cfg)
        self.cpu={'B':CPU(cfg['cpu_bs'])}
        self.cpu.update({'L'+str(v):CPU(cfg['cpu_local']) for v in range(cfg['vehicles'])})
        self.cpu.update({'H'+str(v):CPU(cfg['cpu_helper']) for v in range(cfg['helpers'])})
        self.radio=Radio(cfg);self.ledger=Ledger(cfg);self.flows={};self.events=[]
        self.busy_seconds={n:0. for n in self.cpu};self.rb_seconds=0.
        self.helper_available_seconds=0.;self.helper_total_seconds=0.
        self.price=cfg['price_min'];self.repair_count=0;self.action_count=0;self.actions=[]
        self.deadline_penalties=np.zeros(cfg['vehicles']);self.delay_cost=np.zeros(cfg['vehicles'])
        self.horizon=max(float(cfg.get('budget_horizon',0.)),max(a.deadline+cfg['grace'] for a in self.apps.values()))
        self._refresh()
    @property
    def done(self):return all(a.terminal is not None for a in self.apps.values()) and self.time>=max(a.deadline for a in self.apps.values())
    def set_leader(self,action):
        self.price=float(np.clip(action[0],self.c['price_min'],self.c['price_max']))
        self.radio.phases=np.mod(np.asarray(action[1:]),2*np.pi)
    def _accel_resources(self):
        return resource_index(self)
    def _invalidate_accel(self):
        self._accel_resource_state=None
    def participates(self,node):
        compensation=self.c['sigma']*self.price if self.c['utility_split'] else self.c['fixed_compensation']
        return compensation>=self.c['helper_cost']+self.c['helper_opportunity_cost'] and self._accel_resources()['reserved_count'][node]<self.c['queue_limit']
    def placeable(self):
        r=self._accel_resources()
        if 'placeable' not in r:
            r['placeable']=sorted([t for t in r['unplaced_arrived'] if all(self.tasks[p].node is not None for p in t.preds)],key=lambda t:t.id)
        return list(r['placeable'])
    def candidates(self,t):
        nodes=['L'+str(t.owner),'B']+['H'+str(i) for i in range(self.c['helpers'])]
        epoch=int((self.time+1e-9)/self.c['dt'])
        mask=[];features=[]
        for n in nodes:
            busy=self.cpu[n];q=len(busy.queue)+int(busy.active is not None)
            reachable=self.radio.gain('L'+str(t.owner),n,epoch)>0 if n!='L'+str(t.owner) else True
            valid=(not n.startswith('H') or self.participates(n)) and q<self.c['queue_limit']
            valid=valid and (self.c['allow_wait'] or reachable)
            mask.append(valid)
            features.append([self.cpu[n].hz/1e9,q/10.,math.log1p(self.radio.gain('L'+str(t.owner),n,epoch)*1e10) if n!='L'+str(t.owner) else 0.,self.price,
                             (t.external_bits+sum(t.preds.values()))/1e6,float(valid),self.c['bandwidth']/1e7,float(n.startswith('H'))])
        return nodes,np.asarray(features,dtype=np.float32),np.asarray(mask,dtype=bool)
    def placement_features(self,t,nodes):
        """Predictions only: reservations never enter real FCFS before input readiness."""
        ep=int((self.time+1e-9)/self.c['dt']);rows=[];r=self._accel_resources()
        successors=[x for x in static_index(self)['children'][t.id] if x.node is not None]
        for n in nodes:
            cpu=self.cpu[n]
            running=r['running_cycles'][n]
            queued=r['queued_cycles'][n]
            reserved=r['waiting_cycles'][n]
            flows=r['endpoint_flows'][n]
            pending=sum(f.remaining for f in flows)
            sources=[('L'+str(t.owner),t.external_bits)]+[(self.tasks[p].node,b) for p,b in t.preds.items()]
            transfer=0.;cross=0.;blocked=0.;colocated=0.
            for src,b in sources:
                if b<=0:continue
                if src==n:colocated+=b;continue
                cross+=b
                if src is None:continue
                gain=self.radio.gain(src,n,ep);bw=self.c['bandwidth']/self.c['rb']
                rate=bw*np.log2(1+self.c['tx_power']*gain/(self.c['noise_density']*bw))
                if rate>0:transfer+=b/rate
                else:transfer+=self.c['dt']/(1-self.c['blockage_correlation']+1e-6);blocked+=1
            workload=(running+queued+reserved)/cpu.hz
            service=t.cycles/cpu.hz
            outgoing=sum(x.preds[t.id] for x in successors if x.node!=n)
            remaining=self.apps[t.app].deadline-self.time
            payment=0. if n.startswith('L') else self.price*t.cycles/1e9
            energy=self.c['kappa']*t.cycles*cpu.hz**2 if n.startswith('L') else self.c['tx_power']*transfer
            rows.append([running/cpu.hz,queued/cpu.hz,reserved/cpu.hz,pending/1e6,len(flows)/10.,workload,service,transfer,
                         cross/1e6,colocated/1e6,blocked, outgoing/1e6,remaining,workload+service+transfer,payment,energy])
        return np.asarray(rows,dtype=np.float32)

    def place(self,tid,node):
        t=self.tasks[tid];nodes,_,mask=self.candidates(t)
        raw=node;reason=''
        if t not in self.placeable():raise ValueError('Task not placeable')
        if node not in nodes or not mask[nodes.index(node)]:
            if not self.c['repair']:raise ValueError('Infeasible placement')
            node='L'+str(t.owner);reason='hard_constraint';self.repair_count+=1
        self.action_count+=1;self.actions.append(dict(task=tid,raw=raw,executed=node,reason=reason,time=self.time))
        t.node=node;t.status='waiting';t.contract=self.ledger.contract(node,self.price)
        self._refresh(start_cpu=False);return node,reason
    def _input(self,t,token,src,bits):
        if token in t.inputs:return
        fid=t.id+'<-'+token
        if fid in self.flows:return
        if src==t.node or bits==0:t.inputs.add(token);self._invalidate_accel();return
        self.flows[fid]=Flow(fid,t.id,token,src,t.node,bits,bits,self.time);self._invalidate_accel()
    def _cpu_time_tolerance(self,task,cpu):
        # Eight ulps cover the clock add/subtract and cycle add/subtract roundoff.
        # At t=4s and 4GHz this is about7.2fs, not a fixed100ps early finish.
        return 8*(math.ulp(float(self.time))+math.ulp(float(task.cycles))/cpu.hz
                  +math.ulp(float(task.executed))/cpu.hz)
    def _execute_cpu(self,node,cpu,cycles):
        task=self.tasks[cpu.active]
        executed=min(task.cycles,task.executed+max(0.,cycles))
        actual=executed-task.executed
        self.ledger.execute(task,actual,cpu.hz)
        self.busy_seconds[node]+=actual/cpu.hz
        task.executed=executed;self._invalidate_accel()
    def _complete_cpu(self,node,cpu):
        if cpu.active is None:return False
        task=self.tasks[cpu.active]
        remaining=max(0.,task.cycles-task.executed)
        if remaining/cpu.hz>self._cpu_time_tolerance(task,cpu):return False
        # Account every residual cycle before releasing the non-preemptive CPU.
        self._execute_cpu(node,cpu,remaining)
        task.finish=self.time;task.status='done';cpu.active=None
        self.events.append(dict(kind='complete',task=task.id,node=node,time=self.time))
        return True
    def _refresh(self,start_cpu=True):
        self._invalidate_accel()
        # Release all coincident completions before dependencies and FCFS queues.
        for node,cpu in self.cpu.items():self._complete_cpu(node,cpu)
        changed=True
        while changed:
            changed=False
            for t in static_index(self)['ordered']:
                a=self.apps[t.app]
                if t.node is None or t.status!='waiting' or a.arrival>self.time or a.terminal:continue
                self._input(t,'external','L'+str(t.owner),t.external_bits)
                for p,bits in t.preds.items():
                    if self.tasks[p].status=='done':self._input(t,p,self.tasks[p].node,bits)
                if len(t.inputs)==len(t.preds)+1:
                    t.ready=t.queued=self.time;t.status='queued';self.cpu[t.node].queue.append(t.id);changed=True
            for node,cpu in self.cpu.items():
                if start_cpu and cpu.active is None and cpu.queue:
                    cpu.queue.sort(key=lambda tid:(self.tasks[tid].ready,tid))
                    tid=cpu.queue.pop(0);t=self.tasks[tid];t.start=self.time;t.status='running';cpu.active=tid
                    if t.cycles==0:
                        t.finish=self.time;t.status='done';cpu.active=None;changed=True
                        self.events.append(dict(kind='complete',task=tid,time=self.time,node=node))
            for a in self.apps.values():
                if a.terminal is None and all(self.tasks[tid].status=='done' for tid in a.tasks):
                    a.finish=self.time;a.terminal='success' if self.time<=a.deadline+1e-8 else 'late';changed=True
    def snapshot(self):
        ta=np.array([self.ledger.energy['compute:L'+str(v)]+self.ledger.energy['tx:L'+str(v)]+self.ledger.energy['rx:L'+str(v)] for v in range(self.c['vehicles'])])
        return ta,np.array([self.ledger.pay[v] for v in range(self.c['vehicles'])]),self.ledger.net('B'),self.delay_cost.copy(),self.deadline_penalties.copy()
    def advance(self,duration):
        before=self.snapshot();target=min(self.time+duration,self.horizon)
        while self.time<target:
            self._refresh();epoch=int((self.time+1e-8)/self.c['dt'])
            live=[f for f in self.flows.values() if f.finished is None and self.apps[self.tasks[f.task].app].terminal is None]
            rates=self.radio.rates(live,epoch)
            times=[target,(epoch+1)*self.c['dt']]
            for cpu in self.cpu.values():
                if cpu.active:
                    t=self.tasks[cpu.active];times.append(self.time+(t.cycles-t.executed)/cpu.hz)
            for f in live:
                if rates.get(f.id,0)>0:times.append(self.time+f.remaining/rates[f.id])
            for a in self.apps.values():
                if a.arrival>self.time+1e-8:times.append(a.arrival)
                if not a.deadline_charged and a.deadline>self.time+1e-8:times.append(a.deadline)
                if a.terminal is None and a.deadline+self.c['grace']>self.time+1e-8:times.append(a.deadline+self.c['grace'])
            # Positive representable event increments are never filtered away.
            # Unrepresentable CPU residuals have already been settled by _refresh.
            end=min(t for t in times if t>self.time);dt=end-self.time
            self.helper_available_seconds+=sum(self.participates(n) for n in self.cpu if n.startswith('H'))*dt
            self.helper_total_seconds+=self.c['helpers']*dt
            for a in self.apps.values():
                if a.terminal is None and a.arrival<=self.time:self.delay_cost[a.owner]+=dt
            for n,cpu in self.cpu.items():
                if cpu.active:
                    t=self.tasks[cpu.active]
                    self._execute_cpu(n,cpu,min(max(0.,t.cycles-t.executed),cpu.hz*dt))
            for f in live:
                rate=rates.get(f.id,0.)
                if rate>0:
                    self.rb_seconds+=dt
                    f.remaining=max(0.,f.remaining-rate*dt);f.active_seconds+=dt
                    self.ledger.energy['tx:'+f.src]+=self.c['tx_power']*dt
                    self.ledger.energy['rx:'+f.dst]+=self.c['rx_power']*dt
                else:f.waiting_seconds+=dt
            power=(self.c['irs_elements']*self.c['irs_power_per_element']+self.c['irs_controller_power']) if self.c['irs'] else 0.
            self.ledger.energy['irs']+=power*dt;self.ledger.cost['B']+=power*dt*self.c['irs_cost_per_joule']
            self.time=end
            for node,cpu in self.cpu.items():self._complete_cpu(node,cpu)
            for f in live:
                if f.remaining<=1e-5:
                    f.finished=self.time;self.tasks[f.task].inputs.add(f.token)
            self._refresh()
            for a in self.apps.values():
                if not a.deadline_charged and self.time>=a.deadline-1e-9:
                    a.deadline_charged=True
                    if a.finish is None or a.finish>a.deadline+1e-8:self.deadline_penalties[a.owner]+=1
                if a.terminal is None and self.time>=a.deadline+self.c['grace']-1e-8:
                    a.terminal='unfinished'
                    for tid in a.tasks:
                        t=self.tasks[tid]
                        if t.status!='done':t.status='cancelled'
                        cpu=self.cpu[t.node] if t.node else None
                        if cpu:
                            if cpu.active==tid:cpu.active=None
                            if tid in cpu.queue:cpu.queue.remove(tid)
        self._invalidate_accel()
        after=self.snapshot();de,dp,bs,delay,pen=[a-b for a,b in zip(after,before)]
        reward=-(self.c['reward_delay']*delay+self.c['reward_energy']*de+self.c['reward_payment']*dp+self.c['deadline_penalty']*pen)
        return reward,float(bs)
    def leader_state(self):
        qs=[len(c.queue)+int(c.active is not None) for c in self.cpu.values()]
        remaining=self._accel_resources()['arrived_remaining']
        hs=[self.participates('H'+str(i)) for i in range(self.c['helpers'])]
        ep=int((self.time+1e-9)/self.c['dt'])
        gains=[self.radio.gain('L'+str(v),'B',ep) for v in range(self.c['vehicles'])]
        return np.asarray([np.mean(qs),max(qs),sum(remaining),len(remaining),np.mean(hs) if hs else 0.,np.mean(np.log1p(np.array(gains)*1e10)),np.mean(np.array(gains)==0),self.price],dtype=np.float32)
