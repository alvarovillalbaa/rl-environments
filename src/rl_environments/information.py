"""Hidden-goal sensing with a useful probe and an independent random screen."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import random

VERSION = 'information-discovery/v1'


def integer(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('strict bounded integer required')
    return value


@dataclass(frozen=True)
class InformationConfig:
    prior_zero: Fraction = Fraction(1, 2)
    sensor_accuracy: Fraction = Fraction(3, 4)
    noise_values: int = 256
    horizon: int = 8

    def __post_init__(self):
        for probability in (self.prior_zero, self.sensor_accuracy):
            if type(probability) is not Fraction or not 0 <= probability <= 1 or probability.denominator > 256:
                raise ValueError('bounded exact Fraction probability required')
        integer(self.noise_values, 1, 256)
        integer(self.horizon, 1, 16)


@dataclass(frozen=True)
class InformationObservation:
    kind: str
    value: int | None
    remaining: int
    step: int


@dataclass(frozen=True)
class InformationResult:
    observation: InformationObservation
    reward: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class InformationOutcome:
    probability: Fraction
    result: InformationResult


@dataclass(frozen=True)
class InformationSnapshot:
    version: str
    config: InformationConfig
    seed: int
    actions: tuple[int, ...]
    target: int
    kind: str
    value: int | None
    total_reward: int
    terminated: bool
    truncated: bool


def draw(seed, channel, index, bound):
    """Privileged counter-addressed PRNG; channels do not consume each other's draws."""
    integer(seed, 0, 2**63-1)
    integer(index, 0, 16)
    integer(bound, 1, 256)
    if channel not in ('target', 'probe', 'tv'):
        raise ValueError('unknown random channel')
    raw = f'{VERSION}|{seed}|{channel}|{index}'.encode()
    return random.Random(int.from_bytes(hashlib.sha256(raw).digest(), 'big')).randrange(bound)


def _config(config):
    if type(config) is not InformationConfig:
        raise ValueError('native InformationConfig required')
    return config


def outcome_distribution(config, target, remaining, action):
    """Privileged exact one-step law over ideal uniform draws, conditional on target."""
    _config(config)
    integer(target, 0, 1)
    integer(remaining, 1, config.horizon)
    integer(action, 0, 3)
    terminated = action >= 2
    truncated = not terminated and remaining == 1
    kind = 'probe' if action == 0 else 'tv' if action == 1 else 'commit'
    values = ((target, config.sensor_accuracy), (1-target, 1-config.sensor_accuracy)) if action == 0 else (
        tuple((value, Fraction(1, config.noise_values)) for value in range(config.noise_values)) if action == 1 else ((action-2, Fraction(1)),))
    return tuple(InformationOutcome(probability, InformationResult(
        InformationObservation(kind, value, remaining-1, config.horizon-remaining+1),
        int(action-2 == target) if terminated else 0, terminated, truncated))
        for value, probability in values if probability)


class InformationEnv:
    def __init__(self, config=None):
        self._config = _config(InformationConfig() if config is None else config)
        self._record = None

    @property
    def config(self):
        return self._config

    def _observation(self):
        r = self.snapshot()
        return InformationObservation(r.kind, r.value, self.config.horizon-len(r.actions), len(r.actions))

    def reset(self, *, seed):
        integer(seed, 0, 2**63-1)
        p = self.config.prior_zero
        target = int(draw(seed, 'target', 0, p.denominator) >= p.numerator)
        self._record = InformationSnapshot(VERSION, self.config, seed, (), target, 'reset', None, 0, False, False)
        return self._observation()

    def _sample(self, channel, index, bound):
        return draw(self.snapshot().seed, channel, index, bound)

    def action_mask(self):
        active = self._record is not None and not (self._record.terminated or self._record.truncated)
        return (active,) * 4

    def step(self, action):
        if not self.action_mask()[0]:
            raise RuntimeError('reset an active episode before stepping')
        integer(action, 0, 3)
        r = self._record
        if action == 0:
            p = self.config.sensor_accuracy
            correct = self._sample('probe', r.actions.count(0), p.denominator) < p.numerator
            kind, value = 'probe', r.target if correct else 1-r.target
        elif action == 1:
            kind, value = 'tv', self._sample('tv', r.actions.count(1), self.config.noise_values)
        else:
            kind, value = 'commit', action-2
        actions = r.actions + (action,)
        terminated = action >= 2
        truncated = not terminated and len(actions) == self.config.horizon
        reward = int(value == r.target) if terminated else 0
        self._record = InformationSnapshot(VERSION, self.config, r.seed, actions, r.target, kind, value,
                                           reward, terminated, truncated)
        return InformationResult(self._observation(), reward, terminated, truncated)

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
    if type(record) is not InformationSnapshot or record.version != VERSION:
        raise ValueError('snapshot type/version differs')
    _config(record.config)
    integer(record.seed, 0, 2**63-1)
    integer(record.target, 0, 1)
    integer(record.total_reward, 0, 1)
    if type(record.kind) is not str or record.kind not in ('reset', 'probe', 'tv', 'commit'):
        raise ValueError('snapshot channel differs')
    if record.value is not None:
        integer(record.value, 0, 255)
    if type(record.terminated) is not bool or type(record.truncated) is not bool:
        raise ValueError('strict end flags required')
    if type(record.actions) is not tuple or len(record.actions) > record.config.horizon:
        raise ValueError('bounded immutable action prefix required')
    env = InformationEnv(record.config)
    env.reset(seed=record.seed)
    try:
        for action in record.actions:
            env.step(action)
    except RuntimeError as error:
        raise ValueError('post-terminal action suffix') from error
    if env.snapshot() != record:
        raise ValueError('snapshot differs from complete native prefix replay')
    if complete and not (record.terminated or record.truncated):
        raise ValueError('complete episode required')
    return record


def config_to_dict(config):
    _config(config)
    return {'prior_zero': [config.prior_zero.numerator, config.prior_zero.denominator],
            'sensor_accuracy': [config.sensor_accuracy.numerator, config.sensor_accuracy.denominator],
            'noise_values': config.noise_values, 'horizon': config.horizon}


def _fields(value, cls):
    if type(value) is not dict or set(value) != set(cls.__dataclass_fields__):
        raise ValueError('JSON fields differ')
    return dict(value)


def _fraction(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError('JSON probability pair required')
    n, d = value
    integer(d, 1, 256)
    integer(n, 0, d)
    p = Fraction(n, d)
    if [p.numerator, p.denominator] != value:
        raise ValueError('canonical reduced probability required')
    return p


def config_from_dict(value):
    row = _fields(value, InformationConfig)
    for name in ('prior_zero', 'sensor_accuracy'):
        row[name] = _fraction(row[name])
    return InformationConfig(**row)


def snapshot_to_dict(record):
    validate_snapshot(record)
    return {'version': record.version, 'config': config_to_dict(record.config), 'seed': record.seed,
            'actions': list(record.actions), 'target': record.target, 'kind': record.kind, 'value': record.value,
            'total_reward': record.total_reward, 'terminated': record.terminated, 'truncated': record.truncated}


def snapshot_from_dict(value, *, complete=False):
    row = _fields(value, InformationSnapshot)
    row['config'] = config_from_dict(row['config'])
    if type(row['actions']) is not list:
        raise ValueError('JSON action array required')
    row['actions'] = tuple(row['actions'])
    return validate_snapshot(InformationSnapshot(**row), complete=complete)


def main():
    count = 0
    for seed in range(16):
        for noise in (1, 16, 256):
            env = InformationEnv(InformationConfig(noise_values=noise, horizon=4))
            env.reset(seed=seed)
            env.step(1)
            clue = env.step(0).observation.value
            env.step(2+clue)
            snapshot_from_dict(snapshot_to_dict(env.snapshot()), complete=True)
            count += 1
    print(json.dumps({'passed': True, 'version': VERSION, 'episodes': count}))


if __name__ == '__main__':
    main()
