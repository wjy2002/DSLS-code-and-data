import torch
from dsls.learning import PPO as OriginalPPO
class PPO(OriginalPPO):
 @torch.no_grad()
 def sample(self,o,deterministic=False):
  d=self.model.distribution(o);a=d.probs.argmax() if deterministic else d.sample();self.last_probs=d.probs.cpu().numpy().copy();self.last_entropy=float(d.entropy());return int(a),float(d.log_prob(a))
