import random

from taskforge.target_model import mutate_offline
from taskforge.sandbox import run_candidate

GOLDEN_SOLUTIONS = {
    "add": ("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\n"),
    "is_even": ("def is_even(n):\n    return n % 2 == 0\n", "assert is_even(4) is True\nassert is_even(3) is False\n"),
    "clamp": (
        "def clamp(x, lo, hi):\n    if x < lo:\n        return lo\n    if x > hi:\n        return hi\n    return x\n",
        "assert clamp(5, 0, 10) == 5\nassert clamp(-1, 0, 10) == 0\nassert clamp(99, 0, 10) == 10\n",
    ),
    "all_positive": (
        "def all_positive(nums):\n    return all(n > 0 for n in nums)\n",
        "assert all_positive([1,2,3]) is True\nassert all_positive([1,-2,3]) is False\n",
    ),
}


def test_mutator_applies_across_diverse_shapes_not_pattern_matched():
    """The mutator must not be special-cased to any one of these problems --
    it should find a mutation site via pure AST structure for all of them."""
    for name, (solution, _test) in GOLDEN_SOLUTIONS.items():
        rng = random.Random(f"test:{name}")
        mutated = mutate_offline(solution, rng)
        assert mutated, f"no mutation produced for {name}"


def test_mutations_are_reproducible_given_same_seed():
    solution, _ = GOLDEN_SOLUTIONS["clamp"]
    a = mutate_offline(solution, random.Random("seed-x"))
    b = mutate_offline(solution, random.Random("seed-x"))
    assert a == b


def test_mutated_code_still_parses():
    import ast
    for solution, _test in GOLDEN_SOLUTIONS.values():
        mutated = mutate_offline(solution, random.Random(0))
        ast.parse(mutated)  # must not raise


def test_mutation_actually_changes_behavior_for_most_seeds():
    """Not a hard guarantee for every single seed/task combo (a mutation
    can land on a branch the test doesn't exercise), but across enough
    seeds the offline mutator should break the golden solution's test
    more often than not -- otherwise it isn't doing its job as a
    'target model stand-in that sometimes fails'."""
    solution, test_code = GOLDEN_SOLUTIONS["clamp"]
    fail_count = 0
    trials = 20
    for i in range(trials):
        mutated = mutate_offline(solution, random.Random(f"trial-{i}"))
        outcome = run_candidate(mutated, test_code)
        if not outcome.passed:
            fail_count += 1
    assert fail_count > trials // 2
