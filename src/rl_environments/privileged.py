"""Cue-limited public observations over unchanged two-bit native control."""
from dataclasses import dataclass
from .representation import BitConfig,BitControlEnv,BitObservation,BitSnapshot,integer,snapshot_from_dict as bit_snapshot_from_dict

VERSION='cue-bit/v1'

@dataclass(frozen=True)
class CueConfig:
    bits:int=2
    schedule:str='initial'

    def __post_init__(self):
        integer(self.bits,0,2)
        if type(self.schedule) is not str or self.schedule not in ('always','initial'):raise ValueError('always/initial cue schedule required')

@dataclass(frozen=True)
class CueObservation:
    point:int
    noise:int
    remaining:int
    goal_mask:int
    goal_hint:int|None

@dataclass(frozen=True)
class CueResult:
    observation:CueObservation
    reward:int
    terminated:bool
    truncated:bool

@dataclass(frozen=True)
class CueSnapshot:
    version:str
    cue:CueConfig
    native:BitSnapshot


def project(observation,cue,*,initial):
    if type(observation) is not BitObservation or type(cue) is not CueConfig or type(initial) is not bool:raise ValueError('native observation, cue configuration and strict initial flag required')
    integer(observation.point,0,3);integer(observation.goal,0,3);integer(observation.noise,0,63);integer(observation.remaining,0,64)
    visible=cue.bits if cue.schedule=='always' or initial else 0;mask=(1<<visible)-1
    return CueObservation(observation.point,observation.noise,observation.remaining,mask,observation.goal&mask if mask else None)


class CueBitEnv:
    def __init__(self,config=None,cue=None):
        self._cue=CueConfig() if cue is None else cue
        if type(self._cue) is not CueConfig:raise ValueError('native CueConfig required')
        self._env=BitControlEnv(config)

    @property
    def cue(self):return self._cue

    def reset(self,*,seed):return project(self._env.reset(seed=seed),self.cue,initial=True)

    def step(self,action):
        r=self._env.step(action)
        return CueResult(project(r.observation,self.cue,initial=False),r.reward,r.terminated,r.truncated)

    def action_mask(self):return self._env.action_mask()

    def privileged_observation(self):
        s=self._env.snapshot();return BitObservation(s.point,s.config.goal,s.noise,s.config.horizon-len(s.actions))

    def snapshot(self):return CueSnapshot(VERSION,self.cue,self._env.snapshot())

    def restore(self, record) -> CueObservation:
        if type(record) is not CueSnapshot or record.version!=VERSION or type(record.cue) is not CueConfig or record.cue!=self.cue:raise ValueError('matching cue snapshot required')
        observation = self._env.restore(record.native)
        return project(observation, self.cue, initial=not record.native.actions)


def cue_from_dict(value):
    if type(value) is not dict or set(value)!={'bits','schedule'}:raise ValueError('exact cue fields required')
    return CueConfig(**value)


def snapshot_from_dict(value,*,complete=False):
    if type(complete) is not bool or type(value) is not dict or set(value)!={'version','cue','native'} or value['version']!=VERSION:raise ValueError('exact cue snapshot/version required')
    cue=cue_from_dict(value['cue']);native=bit_snapshot_from_dict(value['native'],complete=complete)
    return CueSnapshot(VERSION,cue,native)
