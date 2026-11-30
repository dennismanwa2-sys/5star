"""Read copied saves, roundtrip into a separate folder, optionally advance one tick."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import sys


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def normalize(value):
    # Candidate 8 adds explicit base-layout metadata; do not hide learned values.
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items() if k != 'input_layout'}
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    return value


def english_summary(model):
    if model is None:
        return None
    state = {}
    for name in ('E', 'W1', 'b1', 'W2', 'b2', 'seen'):
        array = getattr(model, name)
        state[name] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                       'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
    return {'weights': state, 'vocabulary_sha256': digest(model.words),
            'tokens': int(model.tokens), 'loss': float(model.loss)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-root', required=True)
    parser.add_argument('--save', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('legacy', 'off', 'on-load-only'), required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(args.code_root).resolve()))

    def offline(event, _):
        if event in ('socket.connect', 'socket.getaddrinfo'):
            raise RuntimeError('Network disabled during copied-save compatibility check')
    sys.addaudithook(offline)
    from unittest.mock import patch
    from sim import aibot, bioexams, engine, english, slowmodel
    from sim.bots import observe
    from sim.brains import make_brain
    aibot.set_budget(0)
    source = Path(args.save).resolve()
    output = Path(args.output).resolve()
    if source == output or source.parent == output.parent:
        raise ValueError('Roundtrip output must be in a separate directory')
    output.parent.mkdir(parents=True, exist_ok=False)
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    with contextlib.ExitStack() as stack:
        if args.mode != 'legacy':
            enabled = args.mode == 'on-load-only'
            stack.enter_context(patch.object(slowmodel, 'CONDITIONAL_CONTEXT', enabled))
            stack.enter_context(patch.object(bioexams, 'MATCHED_TIMELAPSE', enabled))
        world = engine.load(str(source))
        # Match engine initialization of live saved brains without advancing time.
        for bot in world.bots:
            if bot.alive and bot.brain is None:
                bot.brain = make_brain(bot)
                if bot.is_main and getattr(world, 'english', None) is not None:
                    bot.brain.english = world.english
        before = normalize(world.to_dict())
        english_before = english_summary(getattr(world, 'english', None))
        predictions = []
        slow_models = 0
        for bot in world.bots:
            model = getattr(getattr(bot, 'brain', None), 'slow', None)
            if model is not None:
                slow_models += 1
                obs = observe(world, bot)
                look = slowmodel.spot_look(obs)
                warmth = slowmodel.warmth_of(obs['felt_temp'])
                predictions.append(model.predict(slowmodel.inputs(look, 7, warmth, warmth)))
        assert normalize(world.to_dict()) == before, 'Read-only prediction mutated world'
        engine.save(world, str(output))
        source_english = Path(english.path_for(str(source)))
        if source_english.exists():
            dest_english = Path(english.path_for(str(output)))
            shutil.copyfile(source_english, dest_english)
            position = Path(str(source_english) + '.pos.json')
            if position.exists():
                shutil.copyfile(position, Path(str(dest_english) + '.pos.json'))
        restored = engine.load(str(output))
        for bot in restored.bots:
            if bot.alive and bot.brain is None:
                bot.brain = make_brain(bot)
                if bot.is_main and getattr(restored, 'english', None) is not None:
                    bot.brain.english = restored.english
        assert normalize(restored.to_dict()) == before, 'World roundtrip mismatch'
        assert english_summary(getattr(restored, 'english', None)) == english_before, 'English changed'
        after_tick = None
        if args.mode != 'on-load-only':
            engine.step(world)
            after_tick = digest(normalize(world.to_dict()))
            assert english_summary(getattr(world, 'english', None)) == english_before, 'English trained unexpectedly'
        assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash, 'Input copy changed'
        result = {'mode': args.mode, 'input_sha256': original_hash, 'tick_before': before['tick'],
                  'world_sha256': digest(before), 'slow_models': slow_models,
                  'unknown_predictions': predictions, 'english': english_before,
                  'roundtrip_exact': True, 'one_tick_world_sha256': after_tick}
        (output.parent / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'mode': args.mode, 'roundtrip_exact': True, 'slow_models': slow_models,
                          'english_loaded': english_before is not None, 'tick_before': before['tick']}))


if __name__ == '__main__':
    main()
