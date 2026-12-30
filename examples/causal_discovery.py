"""Independent authored example: observe, intervene and forecast held-out effects."""

from dataclasses import asdict
from fractions import Fraction
import json

from rl_environments.causal import CausalDiscoveryEnv, CopyModel, Forecast, Probe
from rl_environments.causal_conformance import run_causal_conformance


model = CopyModel((None, 0, 1))
env = CausalDiscoveryEnv(model, experiment_budget=2)
initial = env.reset(17)
natural = env.step(Probe())
intervention = env.step(Probe(0, 0))
final = env.step(Forecast(((Fraction(1,2),)*3,)*2))
report = run_causal_conformance(lambda:CausalDiscoveryEnv(model), model)
assert report.passed and final.terminated and final.reward == 0
print(json.dumps({'version':env.version,'initial':asdict(initial),
                  'natural_sample':natural.observation.sample,
                  'do_sample':intervention.observation.sample,
                  'forecast_reward':str(final.reward),'experiments':final.observation.experiments,
                  'conformance_passed':report.passed},sort_keys=True))
