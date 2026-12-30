"""Turn-based private-target communication with a bounded public message channel."""
from dataclasses import dataclass
import hashlib
import random

VERSION = 'cooperation-signaling/v1'


def integer(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('strict bounded integer required')
    return value


@dataclass(frozen=True)
class CooperationConfig:
    targets: int = 4
    symbols: int = 4
    channel: tuple[int, ...] | None = None
    time_limit: int = 2

    def __post_init__(self):
        integer(self.targets, 2, 8)
        integer(self.symbols, 1, 8)
        integer(self.time_limit, 1, 2)
        if self.channel is None:
            object.__setattr__(self, 'channel', tuple(range(self.symbols)))
        if type(self.channel) is not tuple or len(self.channel) != self.symbols:
            raise ValueError('immutable channel permutation required')
        for value in self.channel:
            integer(value, 0, self.symbols-1)
        if set(self.channel) != set(range(self.symbols)):
            raise ValueError('bijective channel required')


@dataclass(frozen=True)
class CooperationObservation:
    role: str
    value: int | None
    remaining: int
    step: int


@dataclass(frozen=True)
class CooperationResult:
    observation: CooperationObservation
    reward: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class CooperationSnapshot:
    version: str
    config: CooperationConfig
    seed: int
    actions: tuple[tuple[str, int], ...]
    target: int
    role: str
    value: int | None
    total_reward: int
    terminated: bool
    truncated: bool


def _config(config):
    if type(config) is not CooperationConfig:
        raise ValueError('native CooperationConfig required')
    return config


def target_for(seed, targets):
    """Privileged seeded target; callers must not pass seeds to policy inputs."""
    integer(seed, 0, 2**63-1)
    integer(targets, 2, 8)
    raw = f'{VERSION}|{seed}|target'.encode()
    return random.Random(int.from_bytes(hashlib.sha256(raw).digest(), 'big')).randrange(targets)


class CooperationEnv:
    def __init__(self, config=None):
        self._config = _config(CooperationConfig() if config is None else config)
        self._record = None

    @property
    def config(self):
        return self._config

    def _observation(self):
        record = self.snapshot()
        count = len(record.actions)
        return CooperationObservation(record.role, record.value, self.config.time_limit-count, count)

    def reset(self, *, seed):
        target = target_for(seed, self.config.targets)
        self._record = CooperationSnapshot(VERSION, self.config, seed, (), target,
                                            'speaker', target, 0, False, False)
        return self._observation()

    def action_mask(self, role):
        if type(role) is not str or role not in ('speaker', 'listener'):
            raise ValueError('explicit speaker/listener role required')
        active = self._record is not None and self._record.role == role
        return (active,) * (self.config.symbols if role == 'speaker' else self.config.targets)

    def step(self, role, action):
        mask = self.action_mask(role)
        if self._record is None or self._record.terminated or self._record.truncated:
            raise RuntimeError('reset an active episode before stepping')
        if not mask[0]:
            raise ValueError('action belongs to the wrong role')
        integer(action, 0, len(mask)-1)
        record = self._record
        actions = record.actions + ((role, action),)
        terminated = role == 'listener'
        truncated = not terminated and len(actions) == self.config.time_limit
        next_role = 'terminal' if terminated or truncated else 'listener'
        value = self.config.channel[action] if next_role == 'listener' else None
        reward = int(action == record.target) if terminated else 0
        self._record = CooperationSnapshot(VERSION, self.config, record.seed, actions, record.target,
                                            next_role, value, reward, terminated, truncated)
        return CooperationResult(self._observation(), reward, terminated, truncated)

    def snapshot(self):
        if self._record is None:
            raise RuntimeError('reset before snapshot')
        return self._record

    def restore(self, record):
        checked = validate_snapshot(record)
        if checked.config != self.config:
            raise ValueError('snapshot belongs to another task')
        self._record = checked
        return self._observation()


def validate_snapshot(record, *, complete=False):
    if type(record) is not CooperationSnapshot or record.version != VERSION:
        raise ValueError('snapshot type/version differs')
    _config(record.config)
    integer(record.seed, 0, 2**63-1)
    integer(record.target, 0, record.config.targets-1)
    integer(record.total_reward, 0, 1)
    if type(record.role) is not str or record.role not in ('speaker', 'listener', 'terminal'):
        raise ValueError('snapshot role differs')
    if record.value is not None:
        integer(record.value, 0, 7)
    if type(record.terminated) is not bool or type(record.truncated) is not bool:
        raise ValueError('strict end flags required')
    if type(record.actions) is not tuple or len(record.actions) > record.config.time_limit:
        raise ValueError('bounded immutable role/action prefix required')
    env = CooperationEnv(record.config)
    env.reset(seed=record.seed)
    try:
        for action in record.actions:
            if type(action) is not tuple or len(action) != 2:
                raise ValueError('immutable role/action pair required')
            env.step(*action)
    except RuntimeError as error:
        raise ValueError('post-terminal action suffix') from error
    if env.snapshot() != record:
        raise ValueError('snapshot differs from complete native prefix replay')
    if complete and not (record.terminated or record.truncated):
        raise ValueError('complete episode required')
    return record


def _fields(value, cls):
    if type(value) is not dict or set(value) != set(cls.__dataclass_fields__):
        raise ValueError('JSON fields differ')
    return dict(value)


def config_to_dict(config):
    _config(config)
    return {'targets': config.targets, 'symbols': config.symbols,
            'channel': list(config.channel), 'time_limit': config.time_limit}


def config_from_dict(value):
    row = _fields(value, CooperationConfig)
    if type(row['channel']) is not list:
        raise ValueError('JSON channel array required')
    row['channel'] = tuple(row['channel'])
    return CooperationConfig(**row)


def snapshot_to_dict(record):
    validate_snapshot(record)
    return {'version': record.version, 'config': config_to_dict(record.config), 'seed': record.seed,
            'actions': [list(action) for action in record.actions], 'target': record.target,
            'role': record.role, 'value': record.value, 'total_reward': record.total_reward,
            'terminated': record.terminated, 'truncated': record.truncated}


def snapshot_from_dict(value, *, complete=False):
    row = _fields(value, CooperationSnapshot)
    row['config'] = config_from_dict(row['config'])
    if type(row['actions']) is not list or any(type(a) is not list for a in row['actions']):
        raise ValueError('JSON role/action arrays required')
    row['actions'] = tuple(tuple(a) for a in row['actions'])
    return validate_snapshot(CooperationSnapshot(**row), complete=complete)
