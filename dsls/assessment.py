"""Independent observation-time application accounting.
Does not redefine historical full-episode metrics or assume unarrived jobs failed.
"""
def application_statistics(applications,observation_time,grace=2.,tolerance=1e-8):
 rows=list(applications);ids=[a['id'] for a in rows]
 if len(ids)!=len(set(ids)):raise ValueError('Duplicate application ids')
 arrived=[a for a in rows if a['arrival']<=observation_time+tolerance];counts=dict(on_time=0,late_completed=0,expired_unfinished=0,violated_running=0,pending_before_deadline=0);observed=[]
 for a in arrived:
  arrival=a['arrival'];deadline=a['deadline'];finish=a['finish']
  if deadline<arrival-tolerance:raise ValueError('Deadline is earlier than arrival')
  if finish is not None:
   if finish<arrival-tolerance or finish>observation_time+tolerance:raise ValueError('Finish outside observed lifetime')
   counts['on_time' if finish<=deadline+tolerance else 'late_completed']+=1;observed.append(finish-arrival)
  else:
   kind='expired_unfinished' if observation_time>=deadline+grace-tolerance else 'violated_running' if observation_time>=deadline-tolerance else 'pending_before_deadline';counts[kind]+=1;observed.append(min(observation_time,deadline+grace)-arrival)
 n=len(arrived);failed=counts['late_completed']+counts['expired_unfinished']+counts['violated_running'];pending=counts['pending_before_deadline']
 return dict(arrived=n,not_arrived=len(rows)-n,**counts,success_rate=counts['on_time']/n if n else None,deadline_violation_rate=failed/n if n else None,success_upper_bound=(counts['on_time']+pending)/n if n else None,deadline_outcomes_final=pending==0,observed_response_mean=sum(observed)/n if n else None,observation_time=observation_time)
