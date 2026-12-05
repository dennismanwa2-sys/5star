import unittest
from sim import chemistry, engine, items, ready
from sim.bots import Bot


class PersonalChemistryTests(unittest.TestCase):
    def test_real_transformation_counts_for_each_holder_after_world_first(self):
        world = engine.new_world(17, size=16)
        adam = world.bots[0]
        teacher = Bot(max(b.id for b in world.bots) + 1, 'Teacher', adam.x, adam.y)
        world.bots.append(teacher)
        world.chem_firsts.append('charcoal')  # another source already made the world-first
        for actor in (teacher, adam):
            stick = items.stick(world, 1.)
            actor.hands[0] = stick
            chemistry.heat_toward(stick, 750, .5)
            for _ in range(200):
                chemistry.step(world, stick, 15.)
            self.assertEqual(stick['kind'], 'charcoal')
            self.assertEqual(chemistry.materials_made(world, actor.id), ['charcoal'])
        self.assertEqual(len([e for e in world.history if e['kind'] == 'chemistry_personal']), 2)
        self.assertFalse(ready.check(world)['reactions'][0])  # one genuine material does not satisfy three
        restored = engine.World.from_dict(world.to_dict())
        self.assertEqual(chemistry.materials_made(restored, adam.id), ['charcoal'])
        before = len(world.history)
        chemistry._note_first(world, adam.hands[0], 'stick')
        self.assertEqual(len(world.history), before)

    def test_legacy_evidence_is_retained_without_crediting_other_people(self):
        world = engine.new_world(19, size=16)
        adam = world.bots[0]
        world.log('Chemistry: the first pottery in this world formed (from clay).', who=adam.id, kind='chemistry')
        world.log('Chemistry: the first metal in this world formed (from ore).', who=None, kind='chemistry')
        self.assertEqual(chemistry.materials_made(world, adam.id), ['pottery'])
