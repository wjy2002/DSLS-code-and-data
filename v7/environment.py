from dsls.env import Environment as OriginalEnvironment
from dsls.channel import Radio
class FastRadio(Radio):
 def __init__(self,c):super().__init__(c);self.gain_cache={}
 def gain(self,a,b,epoch):
  key=(a,b,epoch,self.phases.tobytes(),tuple(sorted(self.override.items())))
  if key not in self.gain_cache:self.gain_cache[key]=super().gain(a,b,epoch)
  return self.gain_cache[key]
class Environment(OriginalEnvironment):
 def __init__(self,c,workload=None):
  super().__init__(c,workload);self.radio=FastRadio(c)
