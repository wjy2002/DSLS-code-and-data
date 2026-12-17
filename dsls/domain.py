from dataclasses import dataclass, field
from collections import defaultdict

@dataclass
class Task:
    id: str
    app: str
    owner: int
    cycles: float
    external_bits: float = 0.
    preds: dict = field(default_factory=dict)
    output_bits: float = 0.
    node: str | None = None
    status: str = "unplaced"
    inputs: set = field(default_factory=set)
    ready: float | None = None
    queued: float | None = None
    start: float | None = None
    finish: float | None = None
    executed: float = 0.
    contract: dict | None = None
    virtual: bool = False

@dataclass
class Application:
    id: str
    owner: int
    arrival: float
    deadline: float
    tasks: list
    finish: float | None = None
    terminal: str | None = None
    deadline_charged: bool = False

@dataclass
class CPU:
    hz: float
    queue: list = field(default_factory=list)
    active: str | None = None

@dataclass
class Flow:
    id: str
    task: str
    token: str
    src: str
    dst: str
    bits: float
    remaining: float
    created: float
    active_seconds: float = 0.
    waiting_seconds: float = 0.
    finished: float | None = None

class Ledger:
    """Economic units/Gcycle; energy is recorded separately in joules."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.pay = defaultdict(float)
        self.revenue = defaultdict(float)
        self.cost = defaultdict(float)
        self.energy = defaultdict(float)

    def contract(self, node, price):
        return dict(node=node, price=price, share=self.cfg['sigma'] if self.cfg['utility_split'] else None,
                    fixed=self.cfg['fixed_compensation'])

    def execute(self, task, cycles, hz):
        if task.virtual: return
        node = task.node
        joules = self.cfg['kappa'] * cycles * hz**2
        self.energy['compute:' + node] += joules
        if node.startswith('L'): return
        g = cycles / 1e9
        p = task.contract['price'] * g
        self.pay[task.owner] += p
        if node == 'B':
            self.revenue['B'] += p
            self.cost['B'] += self.cfg['bs_cost'] * g
        else:
            h = (task.contract['share'] * p if task.contract['share'] is not None else task.contract['fixed'] * g)
            self.revenue[node] += h
            self.revenue['B'] += p - h
            self.cost[node] += (self.cfg['helper_cost'] + self.cfg['helper_opportunity_cost']) * g

    def net(self, node): return self.revenue[node] - self.cost[node]
    def balance(self): return sum(self.pay.values()) - sum(self.revenue.values())
