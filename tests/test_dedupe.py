from taskforge.dedupe import DedupeIndex, ast_signature, jaccard, _shingles


def test_jaccard_basic():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard({"a", "b"}, {"a", "c"}) == 1 / 3


def test_ast_signature_ignores_naming():
    a = "def add(x, y):\n    return x + y\n"
    b = "def sum_two(first, second):\n    return first + second\n"
    assert ast_signature(a) == ast_signature(b)


def test_ast_signature_differs_for_different_structure():
    a = "def f(x):\n    return x + 1\n"
    b = "def f(x):\n    if x > 0:\n        return x\n    return -x\n"
    assert ast_signature(a) != ast_signature(b)


def test_dedupe_index_flags_reworded_duplicate():
    idx = DedupeIndex(threshold=0.6)

    dup, score = idx.find_duplicate(
        "t1",
        "Write is_anagram(s, t) returning True if t is an anagram of s.",
        "def is_anagram(s, t):\n"
        "    if len(s) != len(t):\n        return False\n"
        "    from collections import Counter\n    return Counter(s) == Counter(t)\n",
    )
    assert dup is None  # first task registered, nothing to compare against yet

    dup, score = idx.find_duplicate(
        "t2",
        "Implement anagram_check(word_a, word_b) telling whether word_b rearranges word_a's letters.",
        "def anagram_check(word_a, word_b):\n"
        "    if len(word_a) != len(word_b):\n        return False\n"
        "    from collections import Counter\n    return Counter(word_a) == Counter(word_b)\n",
    )
    assert dup == "t1"
    assert score >= 0.6


def test_dedupe_index_does_not_flag_unrelated_tasks():
    idx = DedupeIndex(threshold=0.85)
    idx.find_duplicate("t1", "Write two_sum(nums, target) returning indices.", "def two_sum(nums, target):\n    return []\n")
    dup, score = idx.find_duplicate(
        "t2",
        "Write topo_sort(num_nodes, edges) returning a topological ordering.",
        "def topo_sort(n, e):\n    return list(range(n))\n",
    )
    assert dup is None
    assert score < 0.85
