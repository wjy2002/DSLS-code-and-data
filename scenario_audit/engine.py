import copy,math,hashlib,json
import numpy as np
from v7.environment import Environment as FastEnvironment
from dsls.assessment import application_statistics
from .common import workload,signature
class MeasuredEnvironment(FastEnvironment):
 def __init__(self,c,case):
  work=workload(c,case);self.workload_sha256=signature(work);self.immutable_work_sha256=signature(work,False);self.monitor=False;super().__init__(c,work);self.monitor=True;self.stamp=0.;self.integrals={};self.active_peak=0;self.cpu_queue_peak={n:0 for n in self.cpu};self.arrival_window=c['apps_per_vehicle']*c['arrival_interval'];self.deadline_window=max(a.deadline for a in self.apps.values());self.sample=self.snapshot_monitor();old_rates=self.radio.rates
  def rates(flows,epoch):
   self.integrate(self.time);out=old_rates(flows,epoch);blocked=sum(self.radio.gain(f.src,f.dst,epoch)<=0 for f in flows);active=sum(out.get(f.id,0)>0 for f in flows);self.sample=self.snapshot_monitor();self.sample.update(radio_active=active,radio_blocked=blocked,radio_resource=len(flows)-active-blocked,radio_pending=len(flows),radio_scheduled=len(out));return out
  self.radio.rates=rates
 def snapshot_monitor(self):
  active=sum(a.arrival<=self.time+1e-9 and a.terminal is None for a in self.apps.values());self.active_peak=max(self.active_peak,active);s={'active_apps':active,'radio_active':0,'radio_blocked':0,'radio_resource':0,'radio_pending':0,'radio_scheduled':0}
  for n,cpu in self.cpu.items():
   q=sum(not self.tasks[u].virtual for u in cpu.queue);self.cpu_queue_peak[n]=max(self.cpu_queue_peak[n],q);s['busy:'+n]=float(cpu.active is not None);s['queue:'+n]=q
  return s
 def integrate(self,end):
  start=self.stamp
  if end<=start:return
  for label,limit in [('full',self.horizon),('arrival',self.arrival_window),('deadline',self.deadline_window)]:
   dt=max(0.,min(end,limit)-start)
   if dt:
    d=self.integrals.setdefault(label,{})
    for k,v in self.sample.items():d[k]=d.get(k,0.)+v*dt
  self.stamp=end
 def _refresh(self,start_cpu=True):
  if self.monitor:self.integrate(self.time)
  super()._refresh(start_cpu)
  if self.monitor:
   radio={k:self.sample[k] for k in ['radio_active','radio_blocked','radio_resource','radio_pending','radio_scheduled']};self.sample=self.snapshot_monitor();self.sample.update(radio)
 def advance(self,duration):
  out=super().advance(duration);self.integrate(self.time);return out
 def diagnostics(self):
  apps=[dict(id=a.id,owner=a.owner,arrival=a.arrival,deadline=a.deadline,finish=a.finish,status=a.terminal) for a in self.apps.values()];stats=application_statistics(apps,self.time,self.c['grace']);windows={}
  for name,limit in [('full',self.horizon),('arrival',self.arrival_window),('deadline',self.deadline_window)]:
   duration=min(self.time,limit);d=self.integrals.get(name,{});capacity=sum(c.hz for c in self.cpu.values());windows[name]=dict(duration=duration,cpu_utilization={n:d.get('busy:'+n,0)/max(duration,1e-20) for n in self.cpu},capacity_weighted_cpu=sum(d.get('busy:'+n,0)*cpu.hz for n,cpu in self.cpu.items())/max(duration*capacity,1e-20),rb_utilization=d.get('radio_active',0)/max(self.c['rb']*duration,1e-20),scheduled_rb_utilization=d.get('radio_scheduled',0)/max(self.c['rb']*duration,1e-20),mean_concurrent_apps=d.get('active_apps',0)/max(duration,1e-20),mean_cpu_queue={n:d.get('queue:'+n,0)/max(duration,1e-20) for n in self.cpu},radio_flow_seconds={k:d.get(k,0) for k in ['radio_active','radio_blocked','radio_resource']})
  arrivals=[a for a in self.apps.values() if a.arrival<=self.time+1e-8];required=sum(t.cycles for t in self.tasks.values() if not t.virtual);executed=sum(t.executed for t in self.tasks.values());waits=[t.start-t.queued for t in self.tasks.values() if not t.virtual and t.start is not None];slacks=[a.deadline-a.finish for a in arrivals if a.finish is not None];bad_finish=[]
  for a in arrivals:
   fs=[self.tasks[u].finish for u in a.tasks]
   if a.finish is not None and (any(f is None for f in fs) or abs(max(fs)-a.finish)>1e-7):bad_finish.append(a.id)
  assert not bad_finish
  flow_groups={}
  for f in self.flows.values():
   scope='output_return' if self.tasks[f.task].virtual else 'external' if f.token=='external' else 'intermediate';src='Local' if f.src.startswith('L') else 'BS' if f.src=='B' else 'HeV';dst='Local' if f.dst.startswith('L') else 'BS' if f.dst=='B' else 'HeV';key=scope+':'+src+'->'+dst;g=flow_groups.setdefault(key,dict(flows=0,bits=0.,transferred_bits=0.,active_seconds=0.,waiting_seconds=0.));g['flows']+=1;g['bits']+=f.bits;g['transferred_bits']+=f.bits-f.remaining;g['active_seconds']+=f.active_seconds;g['waiting_seconds']+=f.waiting_seconds
  return dict(flow_groups=flow_groups,independent=stats,windows=windows,concurrent_apps_peak=self.active_peak,cpu_queue_peak=self.cpu_queue_peak,cpu_wait_mean=float(np.mean(waits)) if waits else 0.,cpu_wait_p95=float(np.quantile(waits,.95)) if waits else 0.,completed_slack_mean=float(np.mean(slacks)) if slacks else None,completed_slack_p10=float(np.quantile(slacks,.1)) if slacks else None,slack_per_app={a.id:a.deadline-a.finish if a.finish is not None else None for a in arrivals},required_gcycles=required/1e9,executed_gcycles=executed/1e9,workload_sha256=self.workload_sha256,immutable_work_sha256=self.immutable_work_sha256,task_finish_consistency=True,applications=apps)
