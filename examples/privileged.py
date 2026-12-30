"""Independent cue-limited native consumer; full goal is privileged teacher input."""
from dataclasses import asdict
import json
from rl_environments.privileged import CueBitEnv,CueConfig,snapshot_from_dict
from rl_environments.representation import BitConfig

def main():
    episodes=0
    for schedule in ('always','initial'):
        for bits in (0,1,2):
            for point in range(4):
                for goal in range(4):
                    env=CueBitEnv(BitConfig(point,goal,0,0,4),CueConfig(bits,schedule));obs=env.reset(seed=17)
                    assert list(asdict(obs))==['point','noise','remaining','goal_mask','goal_hint'];assert obs.goal_mask==(1<<bits)-1;total=0
                    while env.action_mask()[0]:
                        full=env.privileged_observation();error=full.point^full.goal;action=2 if error==0 else 0 if error&1 else 1;r=env.step(action);total+=r.reward
                        if schedule=='initial':assert r.observation.goal_mask==0 and r.observation.goal_hint is None
                    saved=env.snapshot();parsed=snapshot_from_dict(json.loads(json.dumps(asdict(saved))),complete=True);copy=CueBitEnv(saved.native.config,saved.cue);copy.restore(parsed);assert copy.snapshot()==saved and total==10-(point^goal).bit_count();episodes+=1
    print(json.dumps({'profiles':6,'native_episodes':episodes,'public_keys':['point','noise','remaining','goal_mask','goal_hint'],'prefix_replay':True}),flush=True)
if __name__=='__main__':main()
