"""Four-seed water-cue comparisons: private scenes and new islands only.

Controlled learners see identical lake/sea demonstrations at 20 days. Fresh test
scenes wait 13/27 days. Separately compare ordinary 60-day lives with the same
teachers, changing only retention of existing visible water cues. No saved Adam
or English file is loaded; no survival rules or water-kind labels enter his brain.
"""
import argparse
import copy
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sim import bioexams as bio, slowmodel as sm
from sim.world import World
from tools import plant_teaching_test as plant


def scene(world, seed, water, days):
    a,z,d,u,v=bio.scene(world,random.Random(seed),bio.SOIL,bio.SUMMER,True,days,bio._reed,water)
    return sm.inputs(a,d,u,v),z[sm.LOOK.index('plant')]


def probe(world, brain, offset=89000000):
    slow = brain.slow if hasattr(brain,'slow') else brain
    before = copy.deepcopy(slow.to_dict())
    rows=[]
    for water in (True,'sea'):
        guesses=[]; actual=[]
        for i in range(64):
            x,y=scene(world,world.seed*1000003+offset+i,water,13 if i%2 else 27)
            guesses.append(slow.predict(x)[sm.CHANGES.index('plant')]); actual.append(y)
        rows.append({'water':'lake' if water is True else 'sea',
                     'expected':sum(guesses)/len(guesses),'real':sum(actual)/len(actual),
                     'mse':sum((a-b)**2 for a,b in zip(guesses,actual))/len(actual)})
    assert before == slow.to_dict()
    return {'rows':rows,'mse':sum(r['mse'] for r in rows)/len(rows)}


def controlled(seed):
    w=World(seed,5,5); rows=[]
    for enabled in (False,True):
        sm.WATER_CUES=enabled
        learner=sm.SlowModel()
        for i in range(128):
            for water in (True,'sea'):
                a,z,d,u,v=bio.scene(w,random.Random(seed*1000003+i),bio.SOIL,bio.SUMMER,True,20,bio._reed,water)
                learner.learn(sm.inputs(a,d,u,v),[z[sm.LOOK.index(c)] for c in sm.CHANGES],counts=False)
        rows.append({'water_cues':enabled,**probe(w,learner)})
    sm.WATER_CUES=True
    diagnostic=plant.input_diagnostic(seed)
    return {'seed':seed,'controlled':rows,
            'identical_input_pairs_with_cues':diagnostic['identical_input_pairs']}


def live(job):
    seed,enabled,days=job
    sm.WATER_CUES=enabled
    result=plant.run((seed,'plants',days),extra_probe=probe)
    result['water_cues']=enabled
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--days',type=int,default=60)
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,13,29,37])
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--controlled-only',action='store_true')
    a=ap.parse_args()
    for seed in a.seeds:
        print(json.dumps(controlled(seed)),flush=True)
    if not a.controlled_only:
        jobs=[(seed,enabled,a.days) for seed in a.seeds for enabled in (False,True)]
        if a.workers==1:
            for job in jobs:print(json.dumps(live(job)),flush=True)
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                for future in as_completed([pool.submit(live,job) for job in jobs]):
                    print(json.dumps(future.result()),flush=True)


if __name__=='__main__':main()
