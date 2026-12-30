"""Finite two-bit control with fully observed, decision-irrelevant cyclic noise."""
from dataclasses import asdict,dataclass

VERSION='bit-control/v1'


def integer(value,low,high):
    if type(value) is not int or not low<=value<=high:raise ValueError('strict bounded integer required')
    return value


@dataclass(frozen=True)
class BitConfig:
    start:int=0
    goal:int=3
    noise_bits:int=4
    noise_start:int=0
    horizon:int=4

    def __post_init__(self):
        integer(self.start,0,3);integer(self.goal,0,3);integer(self.noise_bits,0,6);integer(self.noise_start,0,(1<<self.noise_bits)-1);integer(self.horizon,1,64)


@dataclass(frozen=True)
class BitObservation:
    point:int
    goal:int
    noise:int
    remaining:int


@dataclass(frozen=True)
class BitResult:
    observation:BitObservation
    reward:int
    terminated:bool
    truncated:bool


@dataclass(frozen=True)
class BitSnapshot:
    version:str
    config:BitConfig
    seed:int
    actions:tuple[int,...]
    point:int
    noise:int
    terminated:bool
    truncated:bool


class BitControlEnv:
    def __init__(self,config=None):
        self._config=BitConfig() if config is None else config
        if type(self._config) is not BitConfig:raise ValueError('native BitConfig required')
        self._record=None

    @property
    def config(self):return self._config

    def _observation(self):
        r=self.snapshot();return BitObservation(r.point,self.config.goal,r.noise,self.config.horizon-len(r.actions))

    def reset(self,*,seed):
        integer(seed,0,2**63-1);self._record=BitSnapshot(VERSION,self.config,seed,(),self.config.start,self.config.noise_start,False,False);return self._observation()

    def action_mask(self):return (self._record is not None and not(self._record.terminated or self._record.truncated),)*3

    def step(self,action):
        if not self.action_mask()[0]:raise RuntimeError('reset an active episode before stepping')
        integer(action,0,2);r=self.snapshot();point=r.point^(1<<action) if action<2 else r.point;actions=r.actions+(action,);terminated=action==2;reward=(-1 if action<2 else 10 if point==self.config.goal else -10);truncated=not terminated and len(actions)==self.config.horizon;noise=(r.noise+1)%(1<<self.config.noise_bits);self._record=BitSnapshot(VERSION,self.config,r.seed,actions,point,noise,terminated,truncated);return BitResult(self._observation(),reward,terminated,truncated)

    def snapshot(self):
        if self._record is None:raise RuntimeError('reset before taking a snapshot')
        return self._record

    def restore(self, record) -> BitObservation:
        if type(record) is not BitSnapshot or type(record.config) is not BitConfig or record.config!=self.config or record.version!=VERSION:raise ValueError('matching native snapshot required')
        expected=_replay(record.config,record.seed,record.actions)
        if type(record.terminated) is not bool or type(record.truncated) is not bool:raise ValueError('strict end flags required')
        integer(record.point,0,3);integer(record.noise,0,(1<<self.config.noise_bits)-1)
        if expected!=record:raise ValueError('snapshot differs from full native prefix')
        self._record=record
        return self._observation()


def _replay(config,seed,actions):
    if type(actions) is not tuple or len(actions)>config.horizon:raise ValueError('bounded immutable actions required')
    env=BitControlEnv(config);env.reset(seed=seed)
    for action in actions:
        try:env.step(action)
        except RuntimeError as error:raise ValueError('action after native end') from error
    return env.snapshot()


def config_from_dict(value):
    if type(value) is not dict or set(value)!={'start','goal','noise_bits','noise_start','horizon'}:raise ValueError('exact native configuration fields required')
    return BitConfig(**value)


def snapshot_from_dict(value,*,complete=False):
    if type(complete) is not bool or type(value) is not dict or set(value)!={'version','config','seed','actions','point','noise','terminated','truncated'} or type(value['actions']) is not list:raise ValueError('exact native snapshot fields required')
    config=config_from_dict(value['config']);record=_replay(config,value['seed'],tuple(value['actions']))
    if asdict(record)!=dict(value,actions=tuple(value['actions'])) or type(value['terminated']) is not bool or type(value['truncated']) is not bool:raise ValueError('serialized snapshot differs from complete replay')
    integer(value['point'],0,3);integer(value['noise'],0,(1<<config.noise_bits)-1)
    if complete and not(record.terminated or record.truncated):raise ValueError('complete native episode required')
    return record
