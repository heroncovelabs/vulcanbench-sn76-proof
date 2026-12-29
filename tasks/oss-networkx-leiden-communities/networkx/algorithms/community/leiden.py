"""Functions for detecting communities based on Leiden Community Detection
algorithm.
"""

import itertools
import math
from collections import defaultdict, deque

import networkx as nx
from networkx.utils import not_implemented_for, py_random_state

__all__ = ["leiden_communities", "leiden_partitions"]

# Randomness parameter of the refinement phase, as recommended in [1]_.
_THETA = 0.01


@not_implemented_for("directed")
@py_random_state("seed")
@nx._dispatchable(edge_attrs="weight")
def leiden_communities(G, weight="weight", resolution=1, max_level=None, seed=None):
    r"""Find a best partition of `G` using Leiden Community Detection

    Leiden Community Detection is an algorithm to extract the community structure
    of a network based on the optimization of the Constant Potts Model (CPM)

    .. math::
        Q = \sum_{c} \left( e_c - \gamma \frac{n_c (n_c - 1)}{2} \right)

    where $e_c$ is the total weight of the edges inside community $c$, $n_c$ is
    the number of nodes in $c$ and $\gamma$ is the resolution parameter.
    It is an improvement upon the Louvain Community Detection algorithm.
    See :any:`louvain_communities`.

    Unlike the Louvain algorithm, it guarantees that communities are well connected in addition
    to being faster and uncovering better partitions. [1]_

    The algorithm works in 3 phases. On the first phase, it adds the nodes to a queue randomly
    and assigns every node to be in its own community. For each node it tries to find the
    maximum positive quality gain by moving each node to all of its neighbor communities
    (or to a new empty community).
    If a node is moved from its community, it adds to the rear of the queue all neighbors of
    the node that do not belong to the node’s new community and that are not in the queue.

    The first phase continues until the queue is empty.

    The second phase consists in refining the partition $P$ obtained from the first phase. It starts
    with a singleton partition $P_{refined}$. Then it merges nodes locally in $P_{refined}$ within
    each community of the partition $P$. Nodes are merged with a community in $P_{refined}$ only if
    both are sufficiently well connected to their community in $P$. This means that after the
    refinement phase is concluded, communities in $P$ sometimes will have been split into multiple
    communities.

    The third phase consists of aggregating the network by building a new network whose nodes are
    now the communities found in the second phase. However, the non-refined partition is used to create
    an initial partition for the aggregate network.

    Once this phase is complete it is possible to reapply the first and second phases creating bigger
    communities with increased quality.

    The above three phases are executed until no quality gain is achieved or `max_level` number
    of iterations have been performed.

    Parameters
    ----------
    G : NetworkX graph
    weight : string or None, optional (default="weight")
        The name of an edge attribute that holds the numerical value
        used as a weight. If None then each edge has weight 1.
    resolution : float, optional (default=1)
        The CPM resolution. It acts as a density threshold: the density of
        links inside communities should exceed it, while the density of links
        between communities should be lower. Higher values yield more and
        smaller communities.
    max_level : int or None, optional (default=None)
        The maximum number of levels (steps of the algorithm) to compute.
        Must be a positive integer or None. If None, then there is no max
        level and the algorithm will run until converged.
    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Returns
    -------
    list
        A list of disjoint sets (partition of `G`). Each set represents one community.
        All communities together contain all the nodes in `G`, and each of them
        induces a connected subgraph of `G`.

    Examples
    --------
    >>> import networkx as nx
    >>> G = nx.barbell_graph(5, 0)
    >>> sorted(map(sorted, nx.community.leiden_communities(G, resolution=0.5, seed=1)))
    [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]

    Notes
    -----
    The order in which the nodes are considered can affect the final output. In the algorithm
    the ordering happens using a random shuffle.

    References
    ----------
    .. [1] Traag, V.A., Waltman, L. & van Eck, N.J. From Louvain to Leiden: guaranteeing
       well-connected communities. Sci Rep 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z

    See Also
    --------
    leiden_partitions
    :any:`louvain_communities`
    """
    partitions = leiden_partitions(G, weight, resolution, seed)
    if max_level is not None:
        if max_level <= 0:
            raise ValueError("max_level argument must be a positive integer or None")
        partitions = itertools.islice(partitions, max_level)
    final_partition = deque(partitions, maxlen=1)
    return final_partition.pop()


@not_implemented_for("directed")
@py_random_state("seed")
@nx._dispatchable(edge_attrs="weight")
def leiden_partitions(G, weight="weight", resolution=1, seed=None):
    """Yield partitions for each level of Leiden Community Detection

    Leiden Community Detection is an algorithm to extract the community
    structure of a network based on the optimization of the Constant Potts Model.

    Each level is generated by executing the three phases of the Leiden Community
    Detection algorithm. See :any:`leiden_communities`.

    Parameters
    ----------
    G : NetworkX graph
    weight : string or None, optional (default="weight")
        The name of an edge attribute that holds the numerical value
        used as a weight. If None then each edge has weight 1.
    resolution : float, optional (default=1)
        The CPM resolution. Higher values yield more and smaller communities.
    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Yields
    ------
    list
        A list of disjoint sets (partition of `G`). Each set represents one community.
        All communities together contain all the nodes in `G`, and each of them
        induces a connected subgraph of `G`. The last yielded partition is the
        one returned by :any:`leiden_communities`.

    References
    ----------
    .. [1] Traag, V.A., Waltman, L. & van Eck, N.J. From Louvain to Leiden: guaranteeing
       well-connected communities. Sci Rep 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z

    See Also
    --------
    leiden_communities
    :any:`louvain_partitions`
    """
    if nx.is_empty(G):
        yield [{u} for u in G]
        return

    # Work on a weighted adjacency of plain dicts. Self-loops are dropped since
    # they contribute a constant to the quality of every partition.
    adj = {u: defaultdict(float) for u in G}
    for u, v, wt in G.edges(data=weight, default=1):
        if u != v:
            adj[u][v] += wt
            adj[v][u] += wt
    sizes = dict.fromkeys(G, 1)
    members = {u: {u} for u in G}
    community = {u: i for i, u in enumerate(G)}

    previous = None
    while True:
        _move_nodes_fast(adj, sizes, community, resolution, seed)
        community = _split_disconnected(adj, community)
        partition = _expand(members, community)
        if partition != previous:
            yield partition
            previous = partition
        if len(partition) == len(adj):
            return
        refined = _refine_partition(adj, sizes, community, resolution, seed)
        if len(set(refined.values())) == len(adj):
            return
        adj, sizes, members, community = _aggregate(
            adj, sizes, members, community, refined
        )


def _move_nodes_fast(adj, sizes, community, resolution, seed):
    """Greedily move nodes between communities of `community` (in place)
    until no move improves the CPM quality.

    Community labels must be integers in ``range(len(adj))``.
    """
    comm_size = defaultdict(int)
    for v, c in community.items():
        comm_size[c] += sizes[v]
    empty = [c for c in range(len(adj)) if c not in comm_size]

    nodes = list(adj)
    seed.shuffle(nodes)
    queue = deque(nodes)
    in_queue = set(nodes)
    while queue:
        v = queue.popleft()
        in_queue.remove(v)
        old = community[v]
        links = defaultdict(float)
        for u, wt in adj[v].items():
            links[community[u]] += wt

        comm_size[old] -= sizes[v]
        best = old
        best_gain = links[old] - resolution * sizes[v] * comm_size[old]
        for c, wt in links.items():
            gain = wt - resolution * sizes[v] * comm_size[c]
            if gain > best_gain:
                best, best_gain = c, gain
        if best_gain < 0:
            # Moving into an empty community has zero gain.
            best = empty.pop()
        comm_size[best] += sizes[v]
        if best == old:
            continue

        community[v] = best
        if comm_size[old] == 0:
            empty.append(old)
        for u in adj[v]:
            if community[u] != best and u not in in_queue:
                queue.append(u)
                in_queue.add(u)


def _split_disconnected(adj, community):
    """Return `community` relabeled with every community split into its
    connected components. Labels are consecutive integers starting at 0.
    """
    split = {}
    labels = itertools.count()
    for source in adj:
        if source in split:
            continue
        label = next(labels)
        split[source] = label
        stack = [source]
        while stack:
            v = stack.pop()
            for u in adj[v]:
                if u not in split and community[u] == community[source]:
                    split[u] = label
                    stack.append(u)
    return split


def _refine_partition(adj, sizes, community, resolution, seed):
    """Return a refinement of `community` in which every refined community
    is connected and well connected to the community of `community` holding it.
    """
    refined = {v: v for v in adj}
    r_size = dict(sizes)
    r_count = dict.fromkeys(adj, 1)
    # Weight between each refined community and the rest of its community.
    r_ext = {
        v: sum(wt for u, wt in adj[v].items() if community[u] == community[v])
        for v in adj
    }
    comm_size = defaultdict(int)
    for v, c in community.items():
        comm_size[c] += sizes[v]

    def well_connected(r, c):
        return r_ext[r] >= resolution * r_size[r] * (comm_size[c] - r_size[r])

    nodes = list(adj)
    seed.shuffle(nodes)
    for v in nodes:
        c = community[v]
        if r_count[refined[v]] > 1 or not well_connected(v, c):
            continue
        links = defaultdict(float)
        for u, wt in adj[v].items():
            if community[u] == c:
                links[refined[u]] += wt
        candidates = [v]
        gains = [0]
        for r, wt in links.items():
            gain = wt - resolution * sizes[v] * r_size[r]
            if gain >= 0 and well_connected(r, c):
                candidates.append(r)
                gains.append(gain)
        # Choose randomly among the non-negative moves, strongly favoring
        # the largest gains.
        max_gain = max(gains)
        weights = [math.exp((gain - max_gain) / _THETA) for gain in gains]
        threshold = seed.random() * sum(weights)
        for target, wt in zip(candidates, weights):
            threshold -= wt
            if threshold < 0:
                break
        if target == v:
            continue

        refined[v] = target
        r_size[target] += sizes[v]
        r_count[target] += 1
        del r_size[v], r_count[v]
        r_ext[target] += r_ext.pop(v) - 2 * links[target]
    return refined


def _aggregate(adj, sizes, members, community, refined):
    """Collapse every refined community into a single node.

    Returns the adjacency, node sizes, original members and initial (non-refined)
    community of the nodes of the aggregate graph.
    """
    index = {}
    for v in adj:
        index.setdefault(refined[v], len(index))
    comm_index = {}
    new_adj = {i: defaultdict(float) for i in range(len(index))}
    new_sizes = dict.fromkeys(new_adj, 0)
    new_members = {i: set() for i in new_adj}
    new_community = {}
    for v in adj:
        i = index[refined[v]]
        new_sizes[i] += sizes[v]
        new_members[i].update(members[v])
        new_community[i] = comm_index.setdefault(community[v], len(comm_index))
        for u, wt in adj[v].items():
            j = index[refined[u]]
            if i != j:
                new_adj[i][j] += wt
    return new_adj, new_sizes, new_members, new_community


def _expand(members, community):
    """Return the partition of the original nodes given by `community`."""
    partition = defaultdict(set)
    for v, c in community.items():
        partition[c].update(members[v])
    return list(partition.values())
