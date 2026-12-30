"""Bounded solvable mazes, native replay and configuration-bound solution proofs."""
from collections import deque
from dataclasses import asdict,dataclass
import hashlib
import json
import math
import random

VERSION='solvable-maze/v1'
GENERATOR='solvable-maze-generator/v1'
CERTIFICATE='maze-solution/v1'
MOVES=((-1,0),(0,1),(1,0),(0,-1))


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(config):return hashlib.sha256(canonical(asdict(config))).hexdigest()


def _integer(value,minimum,maximum):
    if type(value) is not int or not minimum<=value<=maximum:raise ValueError('strict bounded integer required')
    return value


def _coordinate(value,size):
    if type(value) is not tuple or len(value)!=2:raise ValueError('immutable coordinate required')
    for x in value:_integer(x,0,size-1)
    return value


def _path(size,walls,start,goal):
    frontier=deque([start]);parents={start:None}
    while frontier:
        point=frontier.popleft()
        if point==goal:
            actions=[]
            while parents[point] is not None:
                previous,action=parents[point];actions.append(action);point=previous
            return tuple(reversed(actions))
        for action,(dr,dc) in enumerate(MOVES):
            nxt=(point[0]+dr,point[1]+dc)
            if 0<=nxt[0]<size and 0<=nxt[1]<size and nxt not in walls and nxt not in parents:
                parents[nxt]=(point,action);frontier.append(nxt)
    return None


@dataclass(frozen=True)
class MazeConfig:
    size:int
    walls:tuple[tuple[int,int],...]
    start:tuple[int,int]
    goal:tuple[int,int]
    horizon:int=64


def validate_config(config):
    if type(config) is not MazeConfig:raise ValueError('native MazeConfig required')
    _integer(config.size,3,7)
    if config.size not in (3,5,7):raise ValueError('odd size 3/5/7 required')
    _integer(config.horizon,1,128)
    for point in (config.start,config.goal):_coordinate(point,config.size)
    if type(config.walls) is not tuple:raise ValueError('immutable wall list required')
    for point in config.walls:_coordinate(point,config.size)
    if tuple(sorted(set(config.walls)))!=config.walls:raise ValueError('walls must be unique and sorted')
    if config.start==config.goal or config.start in config.walls or config.goal in config.walls:raise ValueError('distinct free terminals required')
    path=_path(config.size,set(config.walls),config.start,config.goal)
    if path is None or len(path)>config.horizon:raise ValueError('task must be solvable within its horizon')
    return config


@dataclass(frozen=True)
class MazeObservation:
    position:tuple[int,int]
    goal:tuple[int,int]
    blocked:tuple[bool,bool,bool,bool]
    remaining:int


@dataclass(frozen=True)
class MazeStep:
    observation:MazeObservation
    reward:float
    collided:bool
    terminated:bool
    truncated:bool


@dataclass(frozen=True)
class MazeSnapshot:
    version:str
    config:MazeConfig
    seed:int
    actions:tuple[int,...]
    position:tuple[int,int]
    total_reward:float
    terminated:bool
    truncated:bool


class MazeEnv:
    version=VERSION

    def __init__(self,config):
        self._config=validate_config(config);self._walls=set(config.walls);self._record=None

    @property
    def config(self):return self._config

    def _blocked(self,point):
        return tuple(not (0<=point[0]+dr<self.config.size and 0<=point[1]+dc<self.config.size)
            or (point[0]+dr,point[1]+dc) in self._walls for dr,dc in MOVES)

    def _observation(self):
        r=self._record
        return MazeObservation(r.position,self.config.goal,self._blocked(r.position),self.config.horizon-len(r.actions))

    def reset(self,*,seed):
        _integer(seed,0,2**63-1)
        self._record=MazeSnapshot(VERSION,self.config,seed,(),self.config.start,0.0,False,False)
        return self._observation()

    def action_mask(self):
        return (self._record is not None and not (self._record.terminated or self._record.truncated),)*4

    def step(self,action):
        _integer(action,0,3)
        if not self.action_mask()[action]:raise RuntimeError('reset required before active steps')
        r=self._record;collided=self._blocked(r.position)[action];dr,dc=MOVES[action]
        position=r.position if collided else (r.position[0]+dr,r.position[1]+dc)
        actions=r.actions+(action,);terminated=position==self.config.goal
        truncated=not terminated and len(actions)==self.config.horizon;reward=1.0 if terminated else -.01
        self._record=MazeSnapshot(VERSION,self.config,r.seed,actions,position,r.total_reward+reward,terminated,truncated)
        return MazeStep(self._observation(),reward,collided,terminated,truncated)

    def snapshot(self):
        if self._record is None:raise RuntimeError('reset required')
        return self._record

    def episode(self):return validate_snapshot(self.snapshot(),complete=True)

    def restore(self,record):
        checked=validate_snapshot(record)
        if checked.config!=self.config:raise ValueError('snapshot belongs to another task')
        self._record=checked
        return self._observation()


def validate_snapshot(record,*,complete=False):
    if type(record) is not MazeSnapshot or record.version!=VERSION:raise ValueError('snapshot version/type differs')
    _integer(record.seed,0,2**63-1)
    if type(record.actions) is not tuple or len(record.actions)>128:raise ValueError('bounded immutable action prefix required')
    if type(record.total_reward) is not float or not math.isfinite(record.total_reward):raise ValueError('finite float reward required')
    if type(record.terminated) is not bool or type(record.truncated) is not bool:raise ValueError('strict end flags required')
    env=MazeEnv(record.config);env.reset(seed=record.seed);_coordinate(record.position,record.config.size)
    try:
        for action in record.actions:env.step(action)
    except RuntimeError as error:raise ValueError('actions after native end') from error
    if canonical(asdict(env.snapshot()))!=canonical(asdict(record)):raise ValueError('snapshot disagrees with native prefix replay')
    if complete and not (record.terminated or record.truncated):raise ValueError('complete episode required')
    return record


@dataclass(frozen=True)
class MazeCertificate:
    version:str
    config_sha256:str
    actions:tuple[int,...]
    shortest_length:int


@dataclass(frozen=True)
class GeneratedMaze:
    version:str
    seed:int
    level:int
    terminal_mode:str
    config:MazeConfig
    certificate:MazeCertificate


def certify(config):
    validate_config(config)
    path=_path(config.size,set(config.walls),config.start,config.goal)
    return MazeCertificate(CERTIFICATE,digest(config),path,len(path))


def verify_certificate(config,certificate):
    validate_config(config)
    if type(certificate) is not MazeCertificate or certificate.version!=CERTIFICATE:raise ValueError('certificate version/type differs')
    if certificate.config_sha256!=digest(config):raise ValueError('certificate configuration identity differs')
    _integer(certificate.shortest_length,1,128)
    if type(certificate.actions) is not tuple or len(certificate.actions)!=certificate.shortest_length:raise ValueError('certificate length differs')
    env=MazeEnv(config);env.reset(seed=0)
    try:
        for action in certificate.actions:env.step(action)
    except RuntimeError as error:raise ValueError('certificate contains post-goal suffix') from error
    record=env.snapshot()
    if not record.terminated or record.truncated:raise ValueError('solution does not reach the goal')
    optimal=_path(config.size,set(config.walls),config.start,config.goal)
    if len(optimal)!=certificate.shortest_length:raise ValueError('solution is not shortest')
    return {'passed':True,'config_sha256':digest(config),'solution_steps':len(certificate.actions),'native_reward':record.total_reward}


def generate_maze(*,seed,level,size=5,terminal_mode='corner',horizon=64):
    _integer(seed,0,2**63-1);_integer(level,0,3);_integer(size,3,7);_integer(horizon,1,128)
    if size not in (3,5,7) or horizon<2*(size-1):raise ValueError('supported size and sufficient generator horizon required')
    rng=random.Random(seed)
    if terminal_mode=='corner':
        corners=((0,0),(0,size-1),(size-1,size-1),(size-1,0));start=corners[rng.randrange(4)];goal=(size-1-start[0],size-1-start[1])
    elif terminal_mode=='edge':
        boundary=[(r,c) for r in range(size) for c in range(size) if (r in (0,size-1))!=(c in (0,size-1))]
        pairs=[(a,b) for a in boundary for b in boundary if abs(a[0]-b[0])+abs(a[1]-b[1])>=size-1]
        start,goal=pairs[rng.randrange(len(pairs))]
    else:raise ValueError('unknown terminal mode')
    candidates=[(r,c) for r in range(size) for c in range(size) if (r,c) not in (start,goal)];rng.shuffle(candidates)
    walls=set();quota=level*(size*size//6)
    for point in candidates:
        if len(walls)==quota:break
        path=_path(size,walls|{point},start,goal)
        if path is not None and len(path)<=horizon:walls.add(point)
    config=MazeConfig(size,tuple(sorted(walls)),start,goal,horizon)
    return GeneratedMaze(GENERATOR,seed,level,terminal_mode,config,certify(config))


def validate_generated(task):
    if type(task) is not GeneratedMaze or task.version!=GENERATOR:raise ValueError('generated-task version/type differs')
    validate_config(task.config)
    expected=generate_maze(seed=task.seed,level=task.level,size=task.config.size,terminal_mode=task.terminal_mode,horizon=task.config.horizon)
    if canonical(asdict(expected.config))!=canonical(asdict(task.config)):raise ValueError('generator provenance does not match task')
    verify_certificate(task.config,task.certificate)
    return task


def _fields(value,cls):
    if type(value) is not dict or set(value)!=set(cls.__dataclass_fields__):raise ValueError('JSON fields differ')
    return dict(value)


def config_from_dict(value):
    v=_fields(value,MazeConfig)
    if type(v['walls']) is not list or any(type(p) is not list for p in v['walls']):raise ValueError('JSON wall arrays required')
    v['walls']=tuple(tuple(p) for p in v['walls'])
    for key in ('start','goal'):
        if type(v[key]) is not list:raise ValueError('JSON coordinates required')
        v[key]=tuple(v[key])
    return validate_config(MazeConfig(**v))


def generated_from_dict(value):
    v=_fields(value,GeneratedMaze);v['config']=config_from_dict(v['config']);c=_fields(v['certificate'],MazeCertificate)
    if type(c['actions']) is not list:raise ValueError('JSON solution array required')
    c['actions']=tuple(c['actions']);v['certificate']=MazeCertificate(**c)
    return validate_generated(GeneratedMaze(**v))


def snapshot_from_dict(value,*,complete=False):
    v=_fields(value,MazeSnapshot);v['config']=config_from_dict(v['config'])
    if type(v['actions']) is not list or type(v['position']) is not list:raise ValueError('JSON action/coordinate arrays required')
    v['actions']=tuple(v['actions']);v['position']=tuple(v['position'])
    return validate_snapshot(MazeSnapshot(**v),complete=complete)


def main():
    count=0
    for seed in (0,1,17):
        for size in (3,5,7):
            for level in range(4):
                for mode in ('corner','edge'):
                    task=generate_maze(seed=seed,level=level,size=size,terminal_mode=mode)
                    generated_from_dict(json.loads(canonical(asdict(task))));count+=1
    print(json.dumps({'passed':True,'generated_and_replayed':count,'version':GENERATOR},sort_keys=True))


if __name__=='__main__':main()
