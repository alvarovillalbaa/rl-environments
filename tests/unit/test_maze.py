from collections import deque
from dataclasses import asdict,replace
import json
import random
import unittest

from rl_environments.maze import (MazeConfig,MazeEnv,MazeCertificate,certify,verify_certificate,
    validate_config,generate_maze,validate_generated,generated_from_dict,snapshot_from_dict,canonical,CERTIFICATE,digest)


class MazeTests(unittest.TestCase):
    def setUp(self):self.config=MazeConfig(3,(),(0,0),(0,2),4)

    def test_hand_solution_and_reward(self):
        c=certify(self.config);self.assertEqual(c.actions,(1,1));self.assertEqual(c.shortest_length,2)
        result=verify_certificate(self.config,c);self.assertTrue(result['passed']);self.assertEqual(result['native_reward'],.99)

    def test_wall_bump_masks_and_boundary(self):
        env=MazeEnv(self.config);self.assertEqual(env.action_mask(),(False,)*4)
        o=env.reset(seed=0);self.assertEqual(o.blocked,(True,False,False,True))
        self.assertEqual(env.action_mask(),(True,)*4)
        r=env.step(0);self.assertTrue(r.collided);self.assertEqual(r.observation.position,(0,0));self.assertEqual(r.reward,-.01)

    def test_goal_wins_at_equal_horizon(self):
        env=MazeEnv(replace(self.config,horizon=2));env.reset(seed=0);env.step(1);r=env.step(1)
        self.assertTrue(r.terminated);self.assertFalse(r.truncated);self.assertEqual(env.action_mask(),(False,)*4)
        with self.assertRaises(RuntimeError):env.step(0)

    def test_native_truncation(self):
        env=MazeEnv(replace(self.config,horizon=2));env.reset(seed=0);env.step(0);r=env.step(0)
        self.assertFalse(r.terminated);self.assertTrue(r.truncated);self.assertEqual(r.observation.remaining,0)

    def test_unsolvable_and_too_short_configs(self):
        for c in (replace(self.config,horizon=1),replace(self.config,walls=((0,1),(1,0))),replace(self.config,start=self.config.goal)):
            with self.assertRaises(ValueError):validate_config(c)

    def test_configuration_types_and_immutability(self):
        for c in (replace(self.config,size=True),replace(self.config,size=4),replace(self.config,walls=[]),
                  replace(self.config,walls=((1,1),(1,1))),replace(self.config,walls=((2,1),(1,1))),
                  replace(self.config,start=(False,0)),replace(self.config,horizon=129)):
            with self.assertRaises(ValueError):MazeEnv(c)
        env=MazeEnv(self.config)
        with self.assertRaises(AttributeError):env.config=replace(self.config,horizon=3)

    def test_observation_hides_map_trace_and_generator(self):
        env=MazeEnv(self.config);o=env.reset(seed=17)
        self.assertEqual(set(asdict(o)),{'position','goal','blocked','remaining'})
        self.assertNotIn('walls',asdict(o));self.assertNotIn('seed',asdict(o))

    def test_invalid_inputs_preserve_state(self):
        env=MazeEnv(self.config);env.reset(seed=17);before=env.snapshot()
        for a in (True,-1,4,1.0,'1'):
            with self.assertRaises(ValueError):env.step(a)
            self.assertEqual(before,env.snapshot())
        for seed in (True,-1,2**63,0.0):
            with self.assertRaises(ValueError):env.reset(seed=seed)
            self.assertEqual(before,env.snapshot())

    def test_snapshot_json_atomic_replay_and_suffix(self):
        env=MazeEnv(self.config);env.reset(seed=17);env.step(1);before=env.snapshot()
        self.assertEqual(snapshot_from_dict(json.loads(canonical(asdict(before)))),before)
        with self.assertRaises(ValueError):snapshot_from_dict(json.loads(canonical(asdict(before))),complete=True)
        for forged in (replace(before,total_reward=0.0),replace(before,position=(2,2)),replace(before,seed=True),replace(before,terminated=1)):
            with self.assertRaises(ValueError):env.restore(forged)
            self.assertEqual(env.snapshot(),before)
        env.step(1);end=env.episode()
        with self.assertRaises(ValueError):env.restore(replace(end,actions=end.actions+(0,)))
        self.assertEqual(env.snapshot(),end)

    def test_generator_replay_and_rng_isolation(self):
        state=random.getstate();a=generate_maze(seed=17,level=3);b=generate_maze(seed=17,level=3)
        self.assertEqual(a,b);self.assertEqual(state,random.getstate())
        self.assertEqual(generated_from_dict(json.loads(canonical(asdict(a)))),a)
        first,second=MazeEnv(a.config),MazeEnv(a.config);first.reset(seed=0);second.reset(seed=0);first.step(0)
        self.assertNotEqual(first.snapshot(),second.snapshot())
        family=[generate_maze(seed=17,level=i) for i in range(4)]
        for left,right in zip(family,family[1:]):
            self.assertTrue(set(left.config.walls)<=set(right.config.walls))
            self.assertLessEqual(left.certificate.shortest_length,right.certificate.shortest_length)

    def test_generated_solutions_independent_breadth_first_search(self):
        for size in (3,5,7):
            for level in range(4):
                for mode in ('corner','edge'):
                    for seed in (0,1,17):
                        task=generate_maze(seed=seed,level=level,size=size,terminal_mode=mode);c=task.config
                        queue=deque([(c.start,0)]);seen={c.start};distance=None
                        while queue:
                            (r,col),d=queue.popleft()
                            if (r,col)==c.goal:distance=d;break
                            for nxt in ((r-1,col),(r,col+1),(r+1,col),(r,col-1)):
                                if all(0<=v<size for v in nxt) and nxt not in c.walls and nxt not in seen:
                                    seen.add(nxt);queue.append((nxt,d+1))
                        self.assertEqual(distance,task.certificate.shortest_length)
                        self.assertLessEqual(len(c.walls),level*(size*size//6));self.assertTrue(verify_certificate(c,task.certificate)['passed'])

    def test_certificate_and_generator_forgery_rejected(self):
        task=generate_maze(seed=17,level=2)
        for cert in (replace(task.certificate,config_sha256='0'*64),replace(task.certificate,actions=(True,)),
                     replace(task.certificate,shortest_length=True),replace(task.certificate,actions=task.certificate.actions+(0,),shortest_length=task.certificate.shortest_length+1)):
            with self.assertRaises(ValueError):verify_certificate(task.config,cert)
        for forged in (replace(task,seed=True),replace(task,seed=18),replace(task,level=True),replace(task,terminal_mode='bad')):
            with self.assertRaises(ValueError):validate_generated(forged)
        raw=json.loads(canonical(asdict(task)));raw['extra']=0
        with self.assertRaises(ValueError):generated_from_dict(raw)


if __name__=='__main__':unittest.main()
