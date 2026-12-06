"""Exact chunk LRU stack distance, independent of cache capacity and timing."""
from array import array


def stack_distances(identities):
    """Count distinct identities since previous touch; cold=-1, hit iff d<slots.

    A Fenwick tree retains one marker at each identity's latest occurrence.
    This models the declared logical access order, not transaction completion
    order. Slot pinning, physical transfer and queue timing remain native work.
    """
    count = len(identities)
    tree = array('i', [0])*(count+1)
    last = {}
    distinct = 0
    distances = array('i')
    for position, key in enumerate(identities, 1):
        previous = last.get(key)
        if previous is None:
            distance = -1
            distinct += 1
        else:
            cursor, older = previous, 0
            while cursor:
                older += tree[cursor]
                cursor -= cursor & -cursor
            distance = distinct-older
            cursor = previous
            while cursor <= count:
                tree[cursor] -= 1
                cursor += cursor & -cursor
        cursor = position
        while cursor <= count:
            tree[cursor] += 1
            cursor += cursor & -cursor
        last[key] = position
        distances.append(distance)
    return distances


def chunk_events(batches, object_sizes, chunk_bytes):
    """Keep partial requested bytes separate from full backing chunk fills."""
    identities, requested, fills = array('I'), array('I'), array('I')
    roles, batch_ids = array('H'), array('H')
    objects = {name: i for i, name in enumerate(object_sizes)}
    # Allocate non-overlapping chunk identities, including padded final slots.
    bases = {};cursor = 0
    for name, size in object_sizes.items():
        bases[name] = cursor
        cursor += (size+chunk_bytes-1)//chunk_bytes
    role_names = [];prefill_events = 0
    for batch in batches:
        batch_id = batch.schedule.batch_id
        phase = batch.schedule.slices[0].phase
        for op in batch.operations:
            if op.op != 'R' or op.object_id not in objects:
                continue
            if op.role not in role_names:
                role_names.append(op.role)
            role = role_names.index(op.role)
            cursor, end = op.offset, op.offset+op.bytes
            if end > object_sizes[op.object_id]:
                raise ValueError('weight access escapes object')
            while cursor < end:
                index, within = divmod(cursor, chunk_bytes)
                size = min(end-cursor, chunk_bytes-within)
                identities.append(bases[op.object_id]+index)
                requested.append(size)
                fills.append(min(chunk_bytes, object_sizes[op.object_id]-index*chunk_bytes))
                roles.append(role);batch_ids.append(batch_id)
                if phase == 'prefill':prefill_events += 1
                cursor += size
    return dict(identities=identities, requested=requested, fills=fills, roles=roles,
                batch_ids=batch_ids, role_names=role_names, prefill_events=prefill_events)
