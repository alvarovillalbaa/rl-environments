"""T2 authored finite bit-control tasks; exact dynamics and atomic native replay."""
from dataclasses import asdict,replace
import unittest
from rl_environments.representation import BitConfig,BitControlEnv,BitObservation,config_from_dict,snapshot_from_dict


class BitControls(unittest.TestCase):
    def test_full_selected_kernel(self):
        count=0
        for bits in (0,2,4):
            for point in range(4):
                for goal in range(4):
                    for noise in range(1<<bits):
                        for action in range(3):
                            env=BitControlEnv(BitConfig(point,goal,bits,noise,4));env.reset(seed=0);r=env.step(action);self.assertEqual(r.observation.point,point^(1<<action) if action<2 else point);self.assertEqual(r.observation.noise,(noise+1)%(1<<bits));self.assertEqual(r.reward,-1 if action<2 else 10 if point==goal else -10);self.assertEqual(r.terminated,action==2);count+=1
        self.assertEqual(count,1008)
    def test_shortest_solution_all_core_states(self):
        for point in range(4):
            for goal in range(4):
                env=BitControlEnv(BitConfig(point,goal));env.reset(seed=1);total=0
                for a in [b for b in range(2) if (point^goal)&(1<<b)]+[2]:r=env.step(a);total+=r.reward
                self.assertEqual(total,10-(point^goal).bit_count());self.assertTrue(r.terminated)
    def test_noise_invariance(self):
        returns=[]
        for noise in range(16):
            env=BitControlEnv(BitConfig(noise_start=noise));env.reset(seed=7);returns.append([env.step(a).reward for a in (0,1,2)])
        self.assertTrue(all(v==returns[0] for v in returns))
    def test_reset_repeats(self):
        env=BitControlEnv();obs=env.reset(seed=0);env.step(1);self.assertEqual(obs,env.reset(seed=9))
    def test_invalid_action_preserves(self):
        env=BitControlEnv();env.reset(seed=1);before=env.snapshot()
        for a in (True,-1,3,0.0,'0',None):
            with self.assertRaises(ValueError):env.step(a)
            self.assertEqual(env.snapshot(),before)
    def test_before_reset(self):
        env=BitControlEnv();self.assertEqual(env.action_mask(),(False,)*3)
        with self.assertRaises(RuntimeError):env.step(0)
    def test_end_masks_and_rejects(self):
        env=BitControlEnv();env.reset(seed=0);env.step(2);self.assertEqual(env.action_mask(),(False,)*3)
        with self.assertRaises(RuntimeError):env.step(0)
    def test_wrong_collect_terminates(self):
        env=BitControlEnv();env.reset(seed=0);r=env.step(2);self.assertEqual(r.reward,-10);self.assertTrue(r.terminated);self.assertFalse(r.truncated)
    def test_flip_truncates(self):
        env=BitControlEnv(BitConfig(horizon=1));env.reset(seed=0);r=env.step(0);self.assertFalse(r.terminated);self.assertTrue(r.truncated)
    def test_collect_at_deadline_precedence(self):
        env=BitControlEnv(BitConfig(start=3,horizon=1));env.reset(seed=0);r=env.step(2);self.assertTrue(r.terminated);self.assertFalse(r.truncated);self.assertEqual(r.reward,10)
    def test_restore_atomic(self):
        env=BitControlEnv();env.reset(seed=0);env.step(0);before=env.snapshot()
        for bad in (replace(before,point=3),replace(before,terminated=True),replace(before,actions=(2,0)),replace(before,point=True)):
            with self.assertRaises(ValueError):env.restore(bad)
            self.assertEqual(env.snapshot(),before)
    def test_strict_json_complete_prefix(self):
        import json
        env=BitControlEnv();env.reset(seed=0);env.step(0);d=json.loads(json.dumps(asdict(env.snapshot())));self.assertEqual(snapshot_from_dict(d),env.snapshot())
        with self.assertRaises(ValueError):snapshot_from_dict(d,complete=True)
        d['noise']=True
        with self.assertRaises(ValueError):snapshot_from_dict(d)
    def test_instance_isolation_and_restore(self):
        a,b=BitControlEnv(),BitControlEnv();a.reset(seed=0);b.reset(seed=0);a.step(0);self.assertNotEqual(a.snapshot(),b.snapshot());b.restore(a.snapshot());self.assertEqual(a.step(1),b.step(1))
    def test_restore_returns_observation_at_each_episode_boundary(self):
        config = BitConfig(goal=1, noise_bits=2, noise_start=3, horizon=2)
        cases = (
            ((), (0, 1, 3, 2), True),
            ((0,), (1, 1, 0, 1), True),
            ((0, 2), (1, 1, 1, 0), False),
            ((0, 1), (3, 1, 1, 0), False),
        )
        for actions, fields, active in cases:
            with self.subTest(actions=actions):
                source = BitControlEnv(config)
                source.reset(seed=8)
                for action in actions:
                    source.step(action)
                for warm in (False, True):
                    receiver = BitControlEnv(config)
                    if warm:
                        receiver.reset(seed=23)
                        receiver.step(2)
                    restored = receiver.restore(source.snapshot())
                    self.assertIs(type(restored), BitObservation)
                    self.assertEqual(restored, BitObservation(*fields))
                    self.assertEqual(receiver.action_mask(), (active,) * 3)
    def test_configuration_and_seed_types(self):
        for kwargs in ({'start':True},{'goal':4},{'noise_bits':7},{'noise_start':16},{'horizon':0}):
            with self.assertRaises(ValueError):BitConfig(**kwargs)
        with self.assertRaises(ValueError):config_from_dict({'start':0})
        with self.assertRaises(ValueError):BitControlEnv().reset(seed=True)
