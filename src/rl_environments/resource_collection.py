"""Deterministic finite resource collection with public feature increments."""

from dataclasses import dataclass


VERSION = "resource-collection/v1"
MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))


@dataclass(frozen=True)
class Board:
    width: int
    height: int
    horizon: int
    walls: tuple[tuple[int, int], ...]
    items: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if any(type(size) is not int or not 2 <= size <= 8 for size in (self.width, self.height)):
            raise ValueError("board dimensions must be integers in [2,8]")
        if type(self.horizon) is not int or not 1 <= self.horizon <= 16:
            raise ValueError("horizon must be an integer in [1,16]")
        if type(self.walls) is not tuple or type(self.items) is not tuple or not 1 <= len(self.items) <= 8:
            raise ValueError("immutable walls and one to eight items required")
        cells = []
        for cell in self.walls:
            self.require_cell(cell)
            cells.append(cell)
        for item in self.items:
            if type(item) is not tuple or len(item) != 3 or type(item[2]) is not int or item[2] not in (0, 1):
                raise ValueError("each item has an integer position and color 0 or 1")
            self.require_cell(item[:2])
            cells.append(item[:2])
        if len(cells) != len(set(cells)) or len(cells) == self.width * self.height:
            raise ValueError("distinct walls and item cells and a free start required")

    def require_cell(self, cell):
        if (type(cell) is not tuple or len(cell) != 2 or any(type(v) is not int for v in cell)
                or not (0 <= cell[0] < self.width and 0 <= cell[1] < self.height)):
            raise ValueError("cell outside board")


@dataclass(frozen=True)
class Observation:
    position: tuple[int, int]
    collected: int
    remaining: int


@dataclass(frozen=True)
class Step:
    observation: Observation
    features: tuple[int, int]
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Snapshot:
    version: str
    board: Board
    seed: int
    start: tuple[int, int]
    actions: tuple[int, ...]
    observation: Observation


class ResourceCollectionEnv:
    """Movement is independent of reward weights and episode ends by clock."""

    version = VERSION

    def __init__(self, board):
        if type(board) is not Board:
            raise ValueError("Board required")
        self._board = board
        self._items = {item[:2]: (i, item[2]) for i, item in enumerate(board.items)}
        self._record = None

    @property
    def board(self):
        return self._board

    def reset(self, *, seed, start):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative 63-bit integer")
        self.board.require_cell(start)
        if start in self.board.walls or start in self._items:
            raise ValueError("start must be a free cell")
        observation = Observation(start, 0, self.board.horizon)
        self._record = Snapshot(VERSION, self.board, seed, start, (), observation)
        return observation

    def action_mask(self):
        active = self._record is not None and self._record.observation.remaining > 0
        return (active,) * len(MOVES)

    def step(self, action):
        if type(action) is not int or not 0 <= action < len(MOVES):
            raise ValueError("action must be an integer in [0,4]")
        if not self.action_mask()[action]:
            raise RuntimeError("reset required before stepping an episode")
        old = self._record
        current = old.observation
        dx, dy = MOVES[action]
        x, y = current.position
        target = (x + dx, y + dy)
        if not (0 <= target[0] < self.board.width and 0 <= target[1] < self.board.height) or target in self.board.walls:
            target = current.position
        collected = current.collected
        features = (0, 0)
        if target in self._items:
            index, color = self._items[target]
            bit = 1 << index
            if not collected & bit:
                collected |= bit
                features = (1 - color, color)
        observation = Observation(target, collected, current.remaining - 1)
        self._record = Snapshot(VERSION, self.board, old.seed, old.start, (*old.actions, action), observation)
        return Step(observation, features, observation.remaining == 0, False)

    def snapshot(self):
        if self._record is None:
            raise RuntimeError("reset required before snapshot")
        return self._record

    def restore(self, record):
        """Check a complete action prefix before replacing live state."""
        if type(record) is not Snapshot or record.version != VERSION or record.board != self.board:
            raise ValueError("snapshot version or board mismatch")
        observation = record.observation
        if (type(record.actions) is not tuple or len(record.actions) > self.board.horizon
                or type(observation) is not Observation or type(observation.collected) is not int
                or type(observation.remaining) is not int):
            raise ValueError("invalid snapshot fields")
        self.board.require_cell(observation.position)
        candidate = ResourceCollectionEnv(self.board)
        candidate.reset(seed=record.seed, start=record.start)
        for action in record.actions:
            candidate.step(action)
        if candidate.snapshot() != record:
            raise ValueError("snapshot disagrees with native replay")
        self._record = candidate.snapshot()
        return self._record.observation
