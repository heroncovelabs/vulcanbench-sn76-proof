"""Functions for detecting communities based on the Leiden community detection
algorithm, optimizing the Constant Potts Model (CPM).
"""

import itertools
import math
import numbers
from collections import deque

import networkx as nx
from networkx.utils import not_implemented_for, py_random_state

__all__ = ["leiden_communities", "leiden_partitions"]

# Tolerance used when comparing gains, to avoid cycling on rounding noise.
_EPS = 1e-12
# Temperature of the randomized choice in the refinement phase (as in Traag et al.).
_THETA = 0.01


@not_implemented_for("directed")
@py_random_state("seed")
@nx._dispatchable(edge_attrs="weight")
def leiden_communities(G, weight=None, resolution=1, max_level=None, seed=None):
    r"""Find a best partition of `G` using Leiden Community Detection

    Leiden Community Detection is an algorithm to extract the community structure
    of a network. It is an improvement upon the Louvain Community Detection
    algorithm. See :any:`louvain_communities`.

    The algorithm optimizes the Constant Potts Model (CPM) quality function

    .. math::
        Q = \sum_{c} \left[ e_c - \gamma \frac{n_c (n_c - 1)}{2} \right]

    where :math:`e_c` is the total weight of the edges inside community :math:`c`,
    :math:`n_c` is the number of nodes in :math:`c` and :math:`\gamma` is the
    `resolution`. Unlike modularity, CPM does not suffer from the resolution limit,
    but at ``resolution=1`` on sparse graphs it produces many small communities.

    Unlike the Louvain algorithm, it guarantees that communities are well connected
    in addition to being faster and uncovering better partitions. [1]_

    The algorithm works in 3 phases. On the first phase, it adds the nodes to a queue
    randomly and assigns every node to be in its own community. For each node it
    tries to find the maximum positive quality gain by moving each node to all of
    its neighbor communities (or to a new empty community). If a node is moved, it
    adds to the rear of the queue all neighbors of the node that do not belong to the
    node's new community and that are not in the queue.

    The first phase continues until the queue is empty.

    The second phase consists in refining the partition $P$ obtained from the first
    phase. It starts with a singleton partition $P_{refined}$. Then it merges nodes
    locally in $P_{refined}$ within each community of the partition $P$. Nodes are
    merged with a community in $P_{refined}$ only if both are sufficiently well
    connected to their community in $P$. This means that after the refinement phase
    is concluded, communities in $P$ sometimes will have been split into multiple
    communities.

    The third phase consists of aggregating the network by building a new network
    whose nodes are now the communities found in the second phase. However, the
    non-refined partition is used to create an initial partition for the aggregate
    network.

    Once this phase is complete it is possible to reapply the first and second
    phases creating bigger communities with increased quality.

    The above three phases are executed until no quality gain is achieved or
    `max_level` number of iterations have been performed.

    Parameters
    ----------
    G : NetworkX graph
    weight : string or None, optional (default=None)
        The name of an edge attribute that holds the numerical value
        used as a weight. If None then each edge has weight 1. Since the CPM
        resolution is compared against edge weights, the default ignores edge
        attributes so that `resolution` keeps its meaning as an edge density.
    resolution : float, optional (default=1)
        The CPM resolution :math:`\gamma`. Higher resolution favors more, smaller
        communities; lower resolution favors fewer, larger communities.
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
        All communities together contain all the nodes in `G`. Every community
        induces a connected subgraph of `G`.

    Examples
    --------
    >>> import networkx as nx
    >>> G = nx.karate_club_graph()
    >>> communities = nx.community.leiden_communities(G, resolution=0.5, seed=1)
    >>> sorted(len(c) for c in communities)  # doctest: +SKIP
    [...]

    Notes
    -----
    The order in which the nodes are considered can affect the final output. In the
    algorithm the ordering happens using a random shuffle, so a fixed `seed` is needed
    for reproducible results.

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
def leiden_partitions(G, weight=None, resolution=1, seed=None):
    """Yield partitions for each level of Leiden Community Detection

    Leiden Community Detection is an algorithm to extract the community
    structure of a network by optimizing the Constant Potts Model (CPM).

    The partitions across levels (steps of the algorithm) form a dendrogram
    of communities. A dendrogram is a diagram representing a tree and each
    level represents a partition of the nodes. Each subsequent level
    refines the partition of the previous level, and its communities are
    larger and have a higher CPM quality. The last yielded partition equals
    the result of :any:`leiden_communities` with the same arguments.

    Each level is generated by executing the three phases of the Leiden Community
    Detection algorithm. See :any:`leiden_communities`.

    Parameters
    ----------
    G : NetworkX graph
    weight : string or None, optional (default=None)
        The name of an edge attribute that holds the numerical value
        used as a weight. If None then each edge has weight 1. Since the CPM
        resolution is compared against edge weights, the default ignores edge
        attributes so that `resolution` keeps its meaning as an edge density.
    resolution : float, optional (default=1)
        The CPM resolution :math:`\\gamma`. Higher resolution favors more, smaller
        communities; lower resolution favors fewer, larger communities.
    seed : integer, random_state, or None (default)
        Indicator of random number generation state.
        See :ref:`Randomness<randomness>`.

    Yields
    ------
    list
        A list of disjoint sets (partition of `G`). Each set represents one community.
        All communities together contain all the nodes in `G`. The yielded partitions
        increase the CPM quality with each iteration.

    References
    ----------
    .. [1] Traag, V.A., Waltman, L. & van Eck, N.J. From Louvain to Leiden: guaranteeing
       well-connected communities. Sci Rep 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z

    See Also
    --------
    leiden_communities
    :any:`louvain_partitions`
    """
    if not isinstance(resolution, numbers.Real) or isinstance(resolution, bool):
        raise TypeError("resolution must be a real number")
    try:
        resolution = float(resolution)
    except OverflowError as err:
        raise ValueError("resolution must be a finite number") from err
    if not math.isfinite(resolution):
        raise ValueError("resolution must be a finite number")

    nodes = list(G)
    index = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    adj = [{} for _ in range(n)]
    for u, v, d in G.edges(data=True):
        if u == v:
            # Self-loops are internal to any community and do not affect moves.
            continue
        wt = 1 if weight is None else d.get(weight, 1)
        i, j = index[u], index[v]
        adj[i][j] = adj[i].get(j, 0) + wt
        adj[j][i] = adj[j].get(i, 0) + wt

    level_adj = adj
    level_size = [1] * n
    orig_to_level = list(range(n))
    labels = list(range(n))
    first = True
    while True:
        labels, moved = _move_nodes(level_adj, level_size, labels, resolution, seed)
        if not moved and not first:
            break
        first = False
        partition_labels = [labels[orig_to_level[i]] for i in range(n)]
        yield _to_partition(nodes, partition_labels)
        if not moved:
            break

        refined = _refine(level_adj, level_size, labels, resolution, seed)
        level_adj, level_size, node_map = _aggregate(level_adj, level_size, refined)
        new_labels = [None] * len(level_size)
        for v, a in enumerate(node_map):
            new_labels[a] = labels[v]
        labels = new_labels
        orig_to_level = [node_map[x] for x in orig_to_level]


def _to_partition(nodes, labels):
    """Group the nodes by label, in order of first appearance."""
    groups = {}
    for u, lab in zip(nodes, labels):
        groups.setdefault(lab, set()).add(u)
    return list(groups.values())


def _move_nodes(adj, size, labels, gamma, seed):
    """Fast local moving phase. Returns (labels, moved) where `moved` tells
    whether any node changed community. The result is split so that every
    community induces a connected subgraph."""
    n = len(adj)
    labels = list(labels)
    comm_size = {}
    for v in range(n):
        comm_size[labels[v]] = comm_size.get(labels[v], 0) + size[v]
    next_label = max(labels, default=-1) + 1

    order = list(range(n))
    seed.shuffle(order)
    queue = deque(order)
    in_queue = [True] * n
    moved = False
    while queue:
        v = queue.popleft()
        in_queue[v] = False
        cur = labels[v]
        sv = size[v]
        wto = {}
        for u, wt in adj[v].items():
            lab = labels[u]
            wto[lab] = wto.get(lab, 0) + wt

        best_label = cur
        best_gain = wto.get(cur, 0) - gamma * sv * (comm_size[cur] - sv)
        for lab, wt in wto.items():
            if lab == cur:
                continue
            gain = wt - gamma * sv * comm_size[lab]
            if gain > best_gain + _EPS:
                best_label, best_gain = lab, gain
        # Moving to a new empty community has gain 0.
        if 0.0 > best_gain + _EPS:
            best_label = next_label
            next_label += 1

        if best_label != cur:
            comm_size[cur] -= sv
            comm_size[best_label] = comm_size.get(best_label, 0) + sv
            labels[v] = best_label
            moved = True
            for u in adj[v]:
                if labels[u] != best_label and not in_queue[u]:
                    in_queue[u] = True
                    queue.append(u)

    labels = _split_disconnected(adj, labels)
    return labels, moved


def _split_disconnected(adj, labels):
    """Give each connected component of each community its own label."""
    n = len(adj)
    new = [None] * n
    next_label = 0
    for s in range(n):
        if new[s] is not None:
            continue
        new[s] = next_label
        stack = [s]
        while stack:
            x = stack.pop()
            for u in adj[x]:
                if new[u] is None and labels[u] == labels[s]:
                    new[u] = next_label
                    stack.append(u)
        next_label += 1
    return new


def _refine(adj, size, labels, gamma, seed):
    """Refinement phase. Returns, for each node, the label of its refined
    community. Refined communities are subsets of the communities in `labels`."""
    n = len(adj)
    refined = list(range(n))
    refined_size = list(size)

    members = {}
    for v in range(n):
        members.setdefault(labels[v], []).append(v)

    for comm, mem in members.items():
        if len(mem) == 1:
            continue
        comm_size = sum(size[v] for v in mem)
        # ext[T]: total weight between refined community T and the rest of comm.
        ext = {}
        for v in mem:
            ext[v] = sum(wt for u, wt in adj[v].items() if labels[u] == comm)

        order = list(mem)
        seed.shuffle(order)
        for v in order:
            # Only singletons that are still unmerged and well connected move.
            if refined[v] != v or refined_size[v] != size[v]:
                continue
            ext_v = ext[v]
            if ext_v < gamma * size[v] * (comm_size - size[v]):
                continue

            wt_to = {}
            for u, wt in adj[v].items():
                if labels[u] == comm:
                    t = refined[u]
                    wt_to[t] = wt_to.get(t, 0) + wt

            cands = []
            for t, wt in wt_to.items():
                s_t = refined_size[t]
                if ext[t] >= gamma * s_t * (comm_size - s_t):
                    gain = wt - gamma * size[v] * s_t
                    if gain >= 0:
                        cands.append((t, gain, wt))
            if not cands:
                continue

            # Randomized choice with probability proportional to exp(gain / theta).
            gmax = max(g for _, g, _ in cands)
            weights = [math.exp((g - gmax) / _THETA) for _, g, _ in cands]
            r = seed.random() * sum(weights)
            acc = 0.0
            chosen = cands[-1]
            for cand, w_ in zip(cands, weights):
                acc += w_
                if r < acc:
                    chosen = cand
                    break
            t, _, wt = chosen

            # ext(T + v) = ext(T) + w(v, comm) - 2 w(v, T)
            ext[t] = ext[t] + ext_v - 2 * wt
            refined_size[t] += size[v]
            refined_size[v] = 0
            refined[v] = t

    return refined


def _aggregate(adj, size, refined):
    """Collapse each refined community into a single node."""
    n = len(adj)
    new_id = {}
    node_map = [0] * n
    for v in range(n):
        r = refined[v]
        if r not in new_id:
            new_id[r] = len(new_id)
        node_map[v] = new_id[r]
    m = len(new_id)
    new_size = [0] * m
    new_adj = [{} for _ in range(m)]
    for v in range(n):
        new_size[node_map[v]] += size[v]
    for v in range(n):
        a = node_map[v]
        for u, wt in adj[v].items():
            b = node_map[u]
            if a != b:
                new_adj[a][b] = new_adj[a].get(b, 0) + wt
    return new_adj, new_size, node_map
