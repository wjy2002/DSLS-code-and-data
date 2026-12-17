import copy
ALGORITHMS=('dsls','dueling_ddqn','shared_td3_relaxation','ppo_fixedbs','random_sac')
ABLATIONS={'no_gnn':{'gnn':False},'no_repair':{'repair':False},'no_irs':{'irs':False},'fixed_compensation':{'utility_split':False},'no_blockage_reference':{'blockage':0.}}
def configuration(base,algorithm,ablation=None):
    if algorithm not in ALGORITHMS:raise ValueError(algorithm)
    c=copy.deepcopy(base)
    if ablation:c.update(ABLATIONS[ablation])
    return c

ALGORITHM_LABELS={'shared_td3_relaxation':'Shared TD3 discrete relaxation (not joint-action MA-TD3)'}
