"""Two private commitments followed by an explicit zero-sum matrix payoff."""
from dataclasses import dataclass

VERSION = 'matrix-game/v1'


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('strict bounded integer required')
    return value


@dataclass(frozen=True)
class MatrixConfig:
    payoffs: tuple[tuple[int, ...], ...] = ((0, -1, 1), (1, 0, -1), (-1, 1, 0))
    time_limit: int = 2

    def __post_init__(self):
        integer(self.time_limit, 1, 2)
        if type(self.payoffs) is not tuple or not 2 <= len(self.payoffs) <= 8:
            raise ValueError('bounded immutable square matrix required')
        for row in self.payoffs:
            if type(row) is not tuple or len(row) != len(self.payoffs):
                raise ValueError('immutable square payoff rows required')
            for value in row:
                integer(value, -16, 16)


@dataclass(frozen=True)
class MatrixObservation:
    role: str
    remaining: int
    step: int


@dataclass(frozen=True)
class MatrixResult:
    observation: MatrixObservation
    row_reward: int
    column_reward: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class MatrixSnapshot:
    version: str
    config: MatrixConfig
    seed: int
    actions: tuple[tuple[str, int], ...]
    role: str
    row_reward: int
    column_reward: int
    terminated: bool
    truncated: bool


class MatrixGameEnv:
    def __init__(self, config=None):
        self._config = MatrixConfig() if config is None else config
        if type(self._config) is not MatrixConfig:
            raise ValueError('native MatrixConfig required')
        self._record = None

    @property
    def config(self):
        return self._config

    def _observation(self):
        record = self.snapshot()
        return MatrixObservation(record.role, self.config.time_limit-len(record.actions), len(record.actions))

    def reset(self, *, seed):
        integer(seed, 0, 2**63-1)
        self._record = MatrixSnapshot(VERSION, self.config, seed, (), 'row', 0, 0, False, False)
        return self._observation()

    def action_mask(self, role):
        if type(role) is not str or role not in ('row', 'column'):
            raise ValueError('explicit row/column role required')
        return (self._record is not None and self._record.role == role,) * len(self.config.payoffs)

    def step(self, role, action):
        mask = self.action_mask(role)
        if self._record is None or self._record.terminated or self._record.truncated:
            raise RuntimeError('reset an active game before stepping')
        if not mask[0]:
            raise ValueError('action belongs to another role')
        integer(action, 0, len(mask)-1)
        record = self._record
        actions = record.actions+((role, action),)
        terminated = role == 'column'
        truncated = not terminated and len(actions) == self.config.time_limit
        reward = self.config.payoffs[actions[0][1]][action] if terminated else 0
        next_role = 'terminal' if terminated or truncated else 'column'
        self._record = MatrixSnapshot(VERSION, self.config, record.seed, actions, next_role, reward, -reward,
                                      terminated, truncated)
        return MatrixResult(self._observation(), reward, -reward, terminated, truncated)

    def snapshot(self):
        if self._record is None:
            raise RuntimeError('reset before snapshot')
        return self._record

    def restore(self, record):
        checked = validate_snapshot(record)
        if checked.config != self.config:
            raise ValueError('snapshot belongs to another game')
        self._record = checked
        return self._observation()


def validate_snapshot(record, *, complete=False):
    if type(record) is not MatrixSnapshot or record.version != VERSION or type(record.config) is not MatrixConfig:
        raise ValueError('snapshot type/version/config differs')
    integer(record.seed, 0, 2**63-1)
    integer(record.row_reward, -16, 16)
    integer(record.column_reward, -16, 16)
    if type(record.role) is not str or record.role not in ('row', 'column', 'terminal'):
        raise ValueError('snapshot role differs')
    if type(record.terminated) is not bool or type(record.truncated) is not bool:
        raise ValueError('strict end flags required')
    if type(record.actions) is not tuple or len(record.actions) > record.config.time_limit:
        raise ValueError('bounded immutable commitment prefix required')
    env = MatrixGameEnv(record.config)
    env.reset(seed=record.seed)
    try:
        for pair in record.actions:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError('immutable role/action pair required')
            env.step(*pair)
    except RuntimeError as error:
        raise ValueError('post-terminal suffix') from error
    if env.snapshot() != record:
        raise ValueError('snapshot differs from full commitment replay')
    if complete and not (record.terminated or record.truncated):
        raise ValueError('complete game required')
    return record


def _fields(value, cls):
    if type(value) is not dict or set(value) != set(cls.__dataclass_fields__):
        raise ValueError('JSON fields differ')
    return dict(value)


def snapshot_to_dict(record):
    validate_snapshot(record)
    return {'version': record.version, 'config': {'payoffs': [list(row) for row in record.config.payoffs],
            'time_limit': record.config.time_limit}, 'seed': record.seed, 'actions': [list(p) for p in record.actions],
            'role': record.role, 'row_reward': record.row_reward, 'column_reward': record.column_reward,
            'terminated': record.terminated, 'truncated': record.truncated}


def snapshot_from_dict(value, *, complete=False):
    row = _fields(value, MatrixSnapshot)
    cfg = _fields(row['config'], MatrixConfig)
    if type(cfg['payoffs']) is not list or any(type(r) is not list for r in cfg['payoffs']):
        raise ValueError('JSON matrix arrays required')
    cfg['payoffs'] = tuple(tuple(r) for r in cfg['payoffs'])
    row['config'] = MatrixConfig(**cfg)
    if type(row['actions']) is not list or any(type(p) is not list for p in row['actions']):
        raise ValueError('JSON commitment arrays required')
    row['actions'] = tuple(tuple(p) for p in row['actions'])
    return validate_snapshot(MatrixSnapshot(**row), complete=complete)
