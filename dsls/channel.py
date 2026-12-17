import hashlib
import math
import numpy as np

class Radio:
    """Synthetic distance-dependent correlated blockage; no building-map claim.
    Stateless segment RNG indices keep exogenous channels independent of policies.
    Orthogonal RBs by default; reuse >1 explicitly includes same-RB interference.
    """
    def __init__(self,cfg):
        self.c=cfg; self.cache={}; self.block_cache={}; self.override={}
        self.tracks=None
        if cfg['mobility']=='taxi':
            from .adapters import taxi
            paths=cfg.get('taxi_files',[])
            if len(paths)<cfg['vehicles']+cfg['helpers']:raise ValueError('Need disjoint trace for each vehicle/helper')
            self.tracks=taxi(paths,cfg.get('gps_reference'))
        self.phases=np.zeros(cfg['irs_groups'])
    def position(self,node,t):
        if node=='I': return np.array(self.c['irs_position'])
        if node=='B': return np.array([300.,0.])
        i=int(node[1:])
        if self.tracks is not None:
            idx=i+(self.c['vehicles'] if node.startswith('H') else 0);tt,x,y=self.tracks[idx];t=t*self.c.get('trajectory_time_scale',1.)
            return np.array([np.interp(t,tt,x),np.interp(t,tt,y)])
        offset=60 if node.startswith('H') else 0
        if self.c['mobility']=='static': return np.array([100.+i*30+offset,3.*i])
        return np.array([100.+i*30+offset+15*t,3.*i+2*math.sin(t/5+i)])
    def rng(self,key):
        h=hashlib.sha256((str(self.c['seed'])+str(key)).encode()).digest()
        return np.random.default_rng(int.from_bytes(h[:8],'little'))
    def segment(self,a,b,epoch):
        pair=tuple(sorted((a,b))); key=(pair,epoch)
        if key in self.cache:return self.cache[key]
        if epoch<0: return 0j
        # Build missing correlated states iteratively, without policy-dependent draws.
        for e in range(epoch+1):
            bk=(pair,e)
            if bk in self.block_cache:continue
            d=np.linalg.norm(self.position(a,e*self.c['dt'])-self.position(b,e*self.c['dt']))
            blk_cfg=self.c.get('irs_blockage',self.c['blockage']) if ('I' in (a,b)) else self.c['blockage'];p=min(.99,blk_cfg*(1+d/1000))
            rr=self.rng(('block',pair,e)); persist=rr.random()<self.c['blockage_correlation']
            previous=self.block_cache.get((pair,e-1),rr.random()<p)
            self.block_cache[bk]=previous if persist else rr.random()<p
        t=epoch*self.c['dt']; d=np.linalg.norm(self.position(a,t)-self.position(b,t))
        blocked=self.override.get(pair,self.block_cache[key])
        attenuation=self.c['blockage_residual'] if blocked else 1.
        z=self.rng(('fade',pair,epoch)).normal(size=(self.c['irs_elements'],2))
        z=(z[:,0]+1j*z[:,1])/np.sqrt(2)
        k=self.c['rician_k'] if self.c['fading']=='rician' else 0.
        z=np.sqrt(k/(k+1))+np.sqrt(1/(k+1))*z
        gain=np.sqrt(1e-3*(1+d)**-2.2*attenuation)*z
        self.cache[key]=gain
        return gain
    def gain(self,a,b,epoch):
        if a==b:return float('inf')
        if np.linalg.norm(self.position(a,epoch*self.c['dt'])-self.position(b,epoch*self.c['dt']))>self.c['coverage']:return 0.
        direct=self.segment(a,b,epoch)
        h=direct[0] if len(direct) else 0j
        if self.c['irs'] and self.c['irs_elements']:
            u=self.segment(a,'I',epoch);v=self.segment('I',b,epoch)
            groups=np.arange(self.c['irs_elements'])*self.c['irs_groups']//self.c['irs_elements']
            h+=np.sum(u*v*np.exp(1j*self.phases[groups]))
        return float(abs(h)**2)
    def rates(self,flows,epoch):
        out={}; used=set(); scheduled=[]
        # Stable order; rotate at slot boundaries for deterministic round-robin fairness.
        ff=sorted(flows,key=lambda f:(f.created,f.id))
        if ff:
            shift=epoch%len(ff);ff=ff[shift:]+ff[:shift]
        for f in ff:
            if f.src in used or f.dst in used:continue
            if len(scheduled)>=self.c['rb']*self.c['reuse']:break
            used.update([f.src,f.dst]);scheduled.append(f)
        bw=self.c['bandwidth']/self.c['rb']
        for i,f in enumerate(scheduled):
            rb=i%self.c['rb']; signal=self.c['tx_power']*self.gain(f.src,f.dst,epoch)
            interference=sum(self.c['tx_power']*self.gain(g.src,f.dst,epoch) for j,g in enumerate(scheduled) if j!=i and j%self.c['rb']==rb)
            out[f.id]=bw*np.log2(1+signal/(self.c['noise_density']*bw+interference))
        return out
