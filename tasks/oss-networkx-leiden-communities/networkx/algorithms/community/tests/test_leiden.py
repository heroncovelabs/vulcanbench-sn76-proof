import pytest

import networkx as nx


def _cpm(G, partition, resolution, weight="weight"):
    return sum(
        G.subgraph(c).size(weight=weight) - resolution * len(c) * (len(c) - 1) / 2
        for c in partition
    )


def test_leiden_with_nx_backend():
    G = nx.karate_club_graph()
    partitions = list(nx.community.leiden_partitions(G, seed=1, backend="networkx"))
    communities = nx.community.leiden_communities(G, seed=1, backend="networkx")
    assert partitions[-1] == communities


@pytest.mark.parametrize("weight", ["weight", None])
def test_cpm_quality(weight):
    G = nx.karate_club_graph()
    singletons = [{u} for u in G]
    for seed in range(5):
        partition = nx.community.leiden_communities(
            G, weight=weight, resolution=0.5, seed=seed
        )
        assert _cpm(G, partition, 0.5, weight) > _cpm(G, singletons, 0.5, weight)


def test_connected_communities():
    G = nx.LFR_benchmark_graph(
        250, 3, 1.5, 0.009, average_degree=5, min_community=20, seed=10
    )
    for resolution in (0.01, 0.1, 1):
        for partition in nx.community.leiden_partitions(
            G, resolution=resolution, seed=3
        ):
            assert nx.community.is_partition(G, partition)
            assert all(nx.is_connected(G.subgraph(c)) for c in partition)


def test_seed_reproducible():
    G = nx.LFR_benchmark_graph(
        250, 3, 1.5, 0.009, average_degree=5, min_community=20, seed=10
    )
    partition1 = nx.community.leiden_communities(G, resolution=0.05, seed=7)
    partition2 = nx.community.leiden_communities(G, resolution=0.05, seed=7)
    assert partition1 == partition2


def test_barbell():
    G = nx.barbell_graph(5, 0)
    partition = nx.community.leiden_communities(G, resolution=0.5, seed=1)
    assert sorted(map(sorted, partition)) == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]


def test_modularity_increase():
    G = nx.LFR_benchmark_graph(
        250, 3, 1.5, 0.009, average_degree=5, min_community=20, seed=10
    )
    partition = [{u} for u in G.nodes()]
    mod = nx.community.modularity(G, partition)
    partition = nx.community.leiden_communities(G, resolution=0.01)

    assert nx.community.modularity(G, partition) > mod


def test_valid_partition():
    G = nx.LFR_benchmark_graph(
        250, 3, 1.5, 0.009, average_degree=5, min_community=20, seed=10
    )
    partition = nx.community.leiden_communities(G)

    assert nx.community.is_partition(G, partition)


def test_partition_iterator():
    G = nx.path_graph(15)
    parts_iter = nx.community.leiden_partitions(G, resolution=0.1, seed=42)
    first_part = next(parts_iter)
    first_copy = [s.copy() for s in first_part]

    # check 1st part stays fixed even after 2nd iteration (like gh-5901 in louvain)
    assert first_copy[0] == first_part[0]
    second_part = next(parts_iter)
    assert first_copy[0] == first_part[0]


def test_none_weight_param():
    G = nx.karate_club_graph()
    nx.set_edge_attributes(
        G, {edge: i * i for i, edge in enumerate(G.edges)}, name="foo"
    )

    partition1 = nx.community.leiden_communities(
        G, weight=None, resolution=0.5, seed=2
    )
    partition2 = nx.community.leiden_communities(
        G, weight="foo", resolution=0.5, seed=2
    )
    partition3 = nx.community.leiden_communities(
        G, weight="weight", resolution=0.5, seed=2
    )

    assert partition1 != partition2
    assert partition2 != partition3


def test_quality():
    G = nx.LFR_benchmark_graph(
        250, 3, 1.5, 0.009, average_degree=5, min_community=20, seed=10
    )
    H = nx.MultiGraph(G)

    partition = nx.community.leiden_communities(G, resolution=0.01)
    partition2 = nx.community.leiden_communities(H, resolution=0.01)

    quality = nx.community.partition_quality(G, partition)[0]
    quality2 = nx.community.partition_quality(H, partition2)[0]

    assert quality >= 0.65
    assert quality2 >= 0.65


def test_resolution():
    G = nx.LFR_benchmark_graph(
        250, 3, 1.5, 0.009, average_degree=5, min_community=20, seed=10
    )

    partition1 = nx.community.leiden_communities(G, resolution=0.5, seed=12)
    partition2 = nx.community.leiden_communities(G, seed=12)
    partition3 = nx.community.leiden_communities(G, resolution=2, seed=12)

    assert len(partition1) <= len(partition2)
    assert len(partition2) <= len(partition3)


def test_empty_graph():
    G = nx.Graph()
    G.add_nodes_from(range(5))
    expected = [{0}, {1}, {2}, {3}, {4}]
    assert nx.community.leiden_communities(G) == expected


def test_directed_not_implemented():
    G = nx.cycle_graph(4, create_using=nx.DiGraph)
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.community.leiden_communities(G)


def test_max_level():
    G = nx.LFR_benchmark_graph(
        250, 3, 1.5, 0.009, average_degree=5, min_community=20, seed=10
    )
    parts_iter = nx.community.leiden_partitions(G, resolution=0.05, seed=42)
    for max_level, expected in enumerate(parts_iter, 1):
        partition = nx.community.leiden_communities(
            G, resolution=0.05, max_level=max_level, seed=42
        )
        assert partition == expected
    assert max_level > 1  # Ensure we are actually testing max_level
    # max_level is an upper limit; it's okay if we stop before it's hit.
    partition = nx.community.leiden_communities(
        G, resolution=0.05, max_level=max_level + 1, seed=42
    )
    assert partition == expected
    with pytest.raises(
        ValueError, match="max_level argument must be a positive integer"
    ):
        nx.community.leiden_communities(G, max_level=0)
