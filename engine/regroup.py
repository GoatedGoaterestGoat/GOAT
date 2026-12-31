"""Summaries built before the harness grouped turns as it does now, carried over once and never rebuilt (the user,
2026-12-31).

mv2 now reads the prompts Claude answers together as one turn (prompts queued while Claude is busy, notices of
background tasks delivered together, mv2's own deliveries sent in one go), and a scheduled task's firing stored hidden
as a turn of its own. GOAT keys its trees by turn and lays its 100-turn summaries over turn numbers, so what it built
before no longer matches. Per agent, once:
- The tree of a batch's reply, stored under the turn of the batch's last prompt, moves to the batch's turn. The
  batch's other prompts were turns with nothing to summarize, and had none.
- Each block summary is kept, its text unchanged, with the range its turns have now: it ends after the last turn
  whose old turns all ended by its old last turn, so a block that split a batch ends before it, and the next block
  takes the batch whole. Summaries built later go on from where the kept ones end (levels.Frame).
- A firing that was part of a turn whose tree is built stays part of it, so that tree still fits; one after them is
  a turn of its own. Which ones stay is recorded, so every later read groups them the same way (apply).
Turn.pieces says how many turns each turn was before. What this changes is copied under regroup-backup/ first, so it
can be undone by hand; regroup.json records it, and once it says done this never runs again. No model is asked.
"""
import shutil
import time
from bisect import bisect_right

from .store import ensure, now, read, write

RECORD = 'regroup.json'
BACKUP = 'regroup-backup'
WAIT_SECONDS = 120  # for another process converting the same agent


def done(store) -> bool:
    try:
        return read(store.directory / RECORD).get('done') is True
    except (OSError, ValueError, AttributeError):
        return False


def convert(store, every, wait=True) -> dict | None:
    """Carry the agent's built summaries over to how `every` (all its turns, oldest first) is grouped now, once.
    Returns what it did, or None when it was done already, or, without `wait`, another process is converting it."""
    if done(store):
        return None
    from .pipeline import conversation
    turns = conversation(every)
    if all(turn.pieces == 1 for turn in turns) or not (_records(store) or _moves(turns) or
                                                         _inside(store, turns, _moves(turns))):
        try:  # where the record can't be written, the next read finds nothing to carry over again
            write(store.directory / RECORD, {'schema': 1, 'at': now(), 'turns': len(turns), 'before': len(turns),
                                            'trees': 0, 'origin': 0, 'kept': [], 'summaries': 0, 'done': True})
        except OSError:
            pass
        return {'trees': 0, 'summaries': 0}
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        held = store.regroup_lock()
        if held is not None:
            break
        if not wait:
            return None
        if time.monotonic() > deadline:
            raise TimeoutError('another process has been carrying the summaries over for too long')
        time.sleep(0.2)
    with held:
        if done(store):
            return None
        return _convert(store, turns)


def _api() -> str | None:
    """The plugin API version this conversion ran under (1.28 marks the regrouping), for the record."""
    try:
        from multiverse.plugins.loader import API_VERSION
        return '.'.join(str(part) for part in API_VERSION)
    except (ImportError, AttributeError):
        return None


def _unfinished(store):
    """The backup of a conversion that was stopped before it was done, or None."""
    try:
        value = read(store.directory / RECORD)
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict) or value.get('done') or not value.get('backup'):
        return None
    path = store.directory / BACKUP / value['backup']
    return path if path.is_dir() else None


def _moves(turns) -> dict:
    """{the turn ID of a batch's last prompt, which held its reply: the batch's turn ID}"""
    return {turn.prompt.refs[-1]: turn.id for turn in turns
            if turn.pieces > 1 and turn.prompt is not None and turn.prompt.refs[-1] != turn.id}


def apply(store, turns) -> list:
    """`turns` as GOAT groups them once converted: each firing the conversion kept inside a built turn is part of it."""
    try:
        value = read(store.directory / RECORD)
    except (OSError, ValueError):
        return turns
    inside = set(value.get('inside') or ()) if isinstance(value, dict) and value.get('done') else set()
    return _merged(turns, inside) if inside else turns


def _inside(store, turns, moves) -> list:
    """The firings (a turn that counts 0 turns before) whose rows the tree of the turn they were part of holds. A
    batch's tree is looked for under the turn it is moving from (`moves`) too, so a first run and one restarted after
    the trees moved decide the same."""
    former = {new: old for old, new in moves.items()}
    found, base, refs = [], None, set()
    for turn in turns:
        if turn.pieces:
            base, refs = turn, None
            continue
        if base is None or turn.prompt is None:
            continue
        if refs is None:
            refs = set()
            for name in (base.id, former.get(base.id)):
                try:
                    refs = {ref for leaf in read(store.tree_path(name))['leaves'] for ref in leaf['refs']}
                    break
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        if turn.prompt.refs[0] in refs:
            found.append(turn.id)
    return found


def _merged(turns, inside) -> list:
    """`turns` with each turn named in `inside` folded into the one before it, its prompt a leaf as it was then."""
    from .model import Turn
    result = []
    for turn in turns:
        if turn.id in inside and result:
            base = result[-1]
            extra = ([turn.prompt] if turn.prompt is not None else []) + list(turn.leaves)
            result[-1] = Turn(base.id, base.prompt, [*base.leaves, *extra], base.root, base.dropped,
                              base.omitted + turn.omitted, base.pieces)
        else:
            result.append(turn)
    return result


def _convert(store, turns) -> dict:
    from . import levels
    inside = _inside(store, turns, _moves(turns))
    turns = _merged(turns, set(inside))
    ends, total = [], 0
    for turn in turns:
        total += turn.pieces
        ends.append(total)
    moves = _moves(turns)
    result = {'schema': 1, 'at': now(), 'api': _api(), 'turns': len(turns), 'before': total, 'trees': len(moves),
              'inside': inside}
    backup = _unfinished(store)
    if backup is not None:  # a conversion stopped part-way: start again from what it saved
        if store.summaries.exists():
            shutil.rmtree(store.summaries)
        if (backup / 'summaries').exists():
            shutil.copytree(backup / 'summaries', store.summaries)
    else:
        backup = store.directory / BACKUP / now().replace(':', '-')
        ensure(backup / 'trees')
        for former in moves:
            if store.tree_path(former).exists():
                shutil.copy2(store.tree_path(former), backup / 'trees' / store.tree_path(former).name)
        if store.summaries.exists():
            shutil.copytree(store.summaries, backup / 'summaries')
    result['backup'] = backup.name
    records = _records(store)
    store.rekey(moves)
    kept = _kept(records, ends)
    origin = max((span.end for span in kept if span.level == 1), default=0)
    write(store.directory / RECORD, {**result, 'origin': origin, 'kept': [_stored(span) for span in kept],
                                    'summaries': len(kept), 'done': False})
    cache, written = levels.Cache(store), {}
    for span in sorted(kept, key=lambda span: (span.end, span.level)):
        former = records[(span.level, span.former)]
        expected = cache.inputs(turns, span)
        if expected is None:  # its context or a part could not be carried over: build from here on
            break
        record = {**former, 'key': span.key, 'first': span.first, 'last': span.last, 'inputs': expected,
                  'grouping': levels.GROUPING, 'regrouped': {'from': former.get('key'), 'at': result['at']}}
        write(store.summaries / f'{span.key}.json', record)
        cache.saved(span, record)
        written[span.key] = span
    for path in store.summaries.glob('*.json') if store.summaries.exists() else ():
        if path.stem not in written and not _counted_now(path):  # one counted as now stays, checked when used
            path.unlink()
    kept = [span for span in kept if span.key in written]
    origin = max((span.end for span in kept if span.level == 1), default=0)
    result.update(origin=origin, kept=[_stored(span) for span in kept], summaries=len(kept), done=True)
    write(store.directory / RECORD, result)
    store.log(f'carried over {result["trees"]} trees and {len(kept)} block summaries to the turns as they are grouped '
              f'now ({result["before"]} turns before, {result["turns"]} now); copies in {BACKUP}/')
    return result


def _counted_now(path) -> bool:
    try:
        return 'grouping' in read(path)
    except (OSError, ValueError, TypeError):
        return False


def _records(store) -> dict:
    """The stored block summaries by (level, (first, last)), as the turns were counted when they were built. One
    counted as now (carried over already, or built since) is never counted again: after a person undid a conversion,
    the converted files may lie beside the ones moved back."""
    found = {}
    for path in store.summaries.glob('*.json') if store.summaries.exists() else ():
        try:
            record = read(path)
            if 'grouping' in record:
                continue
            found[(int(record['level']), (int(record['first']), int(record['last'])))] = record
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def _kept(records, ends) -> list:
    """The block summaries that carry over, as levels.Span with their new ranges and their former range (`former`).
    Level-1 summaries from the first turn, while each one's range follows the one before; a higher one when all its
    parts carried over."""
    from .levels import FAN_OUT, Span
    chain, start = [], 0
    for first, last in sorted(key for level, key in records if level == 1):
        if first != (chain[-1].former[1] + 1 if chain else 1):
            break
        end = bisect_right(ends, last)
        if end <= start:
            break
        span = Span(1, start, end - start)
        object.__setattr__(span, 'former', (first, last))
        chain.append(span)
        start = end
    kept, below = list(chain), chain
    for level in range(2, 10):
        above = []
        for first, last in sorted(key for found, key in records if found == level):
            parts = [span for span in below if first <= span.former[0] and span.former[1] <= last]
            if len(parts) != FAN_OUT or parts[0].former[0] != first or parts[-1].former[1] != last:
                continue
            span = Span(level, parts[0].start, sum(part.size for part in parts), tuple(parts))
            object.__setattr__(span, 'former', (first, last))
            above.append(span)
        if not above:
            break
        kept += above
        below = above
    return kept


def _stored(span) -> dict:
    return {'level': span.level, 'start': span.start, 'length': span.size,
            'parts': [_stored(part) for part in span.parts]}
