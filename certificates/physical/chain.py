"""Periodic half-filled binary chains. Site zero is the least significant bit."""


def islands(graph):
    unseen = set(graph)
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        queue = [start]
        for current in queue:
            for other in graph[current]:
                if other in unseen:
                    queue.append(other)
                    unseen.remove(other)
        yield sorted(queue)


def generate(length):
    states = [w for w in range(1 << length) if w.bit_count() == length // 2]
    edges = {w: set() for w in states}
    hops = [dict() for _ in range(length)]
    colors = {}
    for w in states:
        rotated = (w >> 1) | ((w & 1) << (length - 1))
        bond = [(w ^ rotated) >> i & 1 for i in range(length)]
        colors[w] = [1 - 2 * (bond[i] ^ bond[(i + 1) % length]) for i in range(length)]
        for i, hop in enumerate(hops):
            triplet = (bond[i - 1], bond[i], bond[(i + 1) % length])
            if triplet in ((0, 1, 1), (1, 1, 0)):
                other = w ^ (1 << i) ^ (1 << ((i + 1) % length))
                hop[w] = other
                edges[w].add(other)
    for hop in hops:
        assert all(hop[t] == s for s, t in hop.items())
    return states, edges, hops, colors, list(islands(edges))
