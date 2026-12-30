"""T2 authored public-cue boundaries and atomic native replay controls."""
from dataclasses import asdict,replace,FrozenInstanceError
import json
import unittest
from rl_environments.privileged import CueBitEnv,CueConfig,CueObservation,project,snapshot_from_dict,cue_from_dict
from rl_environments.representation import BitConfig,BitObservation

class CueContractTests(unittest.TestCase):
    def make(self,bits=2,schedule='initial',goal=3,horizon=4):return CueBitEnv(BitConfig(0,goal,2,1,horizon),CueConfig(bits,schedule))
    def test_bits_are_strict_bounded_integers(self):
        for x in (True,-1,3,1.0,'1'):
            with self.assertRaises(ValueError):CueConfig(x)
    def test_schedule_is_explicit(self):
        for x in (True,0,None,'reset','ALWAYS'):
            with self.assertRaises(ValueError):CueConfig(1,x)
    def test_constructor_requires_native_types(self):
        for config,cue in (({},CueConfig()),(BitConfig(),{})):
            with self.assertRaises(ValueError):CueBitEnv(config,cue)
    def test_public_keys_exclude_full_goal(self):
        obs=self.make().reset(seed=0);self.assertEqual(set(asdict(obs)),{'point','noise','remaining','goal_mask','goal_hint'});self.assertFalse(hasattr(obs,'goal'))
    def test_all_reset_masks_and_hints(self):
        for bits in (0,1,2):
            for goal in range(4):
                o=self.make(bits,goal=goal).reset(seed=0);mask=(1<<bits)-1;self.assertEqual((o.goal_mask,o.goal_hint),(mask,goal&mask if mask else None))
    def test_initial_cue_disappears_after_action(self):
        e=self.make();e.reset(seed=1);o=e.step(0).observation;self.assertEqual((o.goal_mask,o.goal_hint),(0,None))
    def test_always_cue_persists_to_end(self):
        e=self.make(1,'always');e.reset(seed=1);r=e.step(2);self.assertEqual((r.observation.goal_mask,r.observation.goal_hint),(1,1))
    def test_no_cue_aliases_hidden_goals(self):
        a,b=self.make(0,goal=1),self.make(0,goal=3);self.assertEqual(a.reset(seed=7),b.reset(seed=7));self.assertEqual(a.step(0),b.step(0))
    def test_partial_cue_aliases_unrevealed_bit(self):
        a,b=self.make(1,'always',1),self.make(1,'always',3);self.assertEqual(a.reset(seed=7),b.reset(seed=7));self.assertEqual(a.step(1),b.step(1))
    def test_privileged_observation_is_explicit(self):
        e=self.make(0,goal=2);e.reset(seed=4);self.assertEqual(e.privileged_observation().goal,2);self.assertIsNone(e.step(0).observation.goal_hint)
    def test_project_requires_strict_context(self):
        for o,c,initial in (({},CueConfig(),True),(BitObservation(0,0,0,4),{},True),(BitObservation(0,0,0,4),CueConfig(),1)):
            with self.assertRaises(ValueError):project(o,c,initial=initial)
    def test_project_rejects_malformed_native_fields(self):
        for o in (BitObservation(True,0,0,4),BitObservation(0,4,0,4),BitObservation(0,0,64,4),BitObservation(0,0,0,-1)):
            with self.assertRaises(ValueError):project(o,CueConfig(),initial=True)
    def test_reset_reemits_cue_and_isolates_instances(self):
        a,b=self.make(),self.make();root=a.reset(seed=4);self.assertEqual(root,b.reset(seed=4));a.step(0);self.assertEqual(b.snapshot().native.actions,());self.assertEqual(a.reset(seed=4),root)
    def test_records_are_immutable(self):
        e=self.make();o=e.reset(seed=1)
        for obj,name,value in ((o,'goal_hint',0),(e.cue,'bits',0),(e.snapshot(),'version','bad')):
            with self.assertRaises(FrozenInstanceError):setattr(obj,name,value)
    def test_masks_and_invalid_actions_preserve_prefix(self):
        e=self.make();self.assertEqual(e.action_mask(),(False,False,False));e.reset(seed=0);root=e.snapshot()
        for a in (True,-1,3,0.5):
            with self.assertRaises(ValueError):e.step(a)
            self.assertEqual(e.snapshot(),root)
    def test_termination_priority_and_truncation(self):
        a=self.make(horizon=1);a.reset(seed=0);r=a.step(2);self.assertTrue(r.terminated);self.assertFalse(r.truncated)
        b=self.make(horizon=1);b.reset(seed=0);r=b.step(0);self.assertFalse(r.terminated);self.assertTrue(r.truncated)
        with self.assertRaises(RuntimeError):b.step(0)
    def test_seed_and_before_reset_contract(self):
        e=self.make()
        with self.assertRaises(RuntimeError):e.snapshot()
        with self.assertRaises(RuntimeError):e.privileged_observation()
        for seed in (True,-1,2**63):
            with self.assertRaises(ValueError):e.reset(seed=seed)
    def test_roundtrip_and_cross_instance_restore(self):
        e=self.make();e.reset(seed=7);e.step(0);s=e.snapshot();parsed=snapshot_from_dict(json.loads(json.dumps(asdict(s))));b=self.make();b.restore(parsed);self.assertEqual(b.snapshot(),s);self.assertEqual(e.step(1),b.step(1))
    def test_restore_projects_the_cue_from_the_saved_clock(self):
        cases = (((), 0, 1, 2), ((0,), 1, 2, 1), ((0, 2), 1, 3, 0), ((0, 1), 3, 3, 0))
        for bits in (0, 1, 2):
            for schedule in ('initial', 'always'):
                for actions, point, noise, remaining in cases:
                    with self.subTest(bits=bits, schedule=schedule, actions=actions):
                        source = self.make(bits, schedule, goal=2, horizon=2)
                        source.reset(seed=7)
                        for action in actions:
                            source.step(action)
                        receiver = self.make(bits, schedule, goal=2, horizon=2)
                        receiver.reset(seed=13)
                        receiver.step(2)
                        restored = receiver.restore(source.snapshot())
                        mask = (1 << bits) - 1 if schedule == 'always' or not actions else 0
                        self.assertIs(type(restored), CueObservation)
                        self.assertEqual(restored, CueObservation(point, noise, remaining, mask,
                                                                  2 & mask if mask else None))
                        self.assertFalse(hasattr(restored, 'goal'))
                        self.assertEqual(receiver.action_mask(), (remaining > 0,) * 3)
    def test_invalid_restore_is_atomic(self):
        e=self.make();e.reset(seed=0);e.step(0);s=e.snapshot()
        for bad in (replace(s,version='bad'),replace(s,cue=CueConfig(0)),replace(s,native=replace(s.native,point=3)),replace(s,native=replace(s.native,config=BitConfig()))):
            with self.assertRaises(ValueError):e.restore(bad)
            self.assertEqual(e.snapshot(),s)
    def test_strict_json_complete_and_extra_fields(self):
        e=self.make();e.reset(seed=0);d=json.loads(json.dumps(asdict(e.snapshot())))
        with self.assertRaises(ValueError):snapshot_from_dict(d,complete=True)
        for bad in ({**d,'goal':3},{**d,'cue':{'bits':True,'schedule':'initial'}},{**d,'native':{**d['native'],'point':3}}):
            with self.assertRaises(ValueError):snapshot_from_dict(bad)
        with self.assertRaises(ValueError):cue_from_dict({'bits':1,'schedule':'initial','hidden':3})
        e.step(2);self.assertEqual(snapshot_from_dict(json.loads(json.dumps(asdict(e.snapshot()))),complete=True),e.snapshot())
