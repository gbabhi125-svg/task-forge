"""Generates data/tasks.jsonl from Python source (avoids hand-escaping
JSON strings with embedded newlines). Run: python scripts/build_task_bank.py
"""
import json
from pathlib import Path

TASKS = [
    dict(
        task_id="two_sum",
        prompt="Write `two_sum(nums, target)` returning indices of the two numbers that add to target, or None.",
        golden_solution=(
            "def two_sum(nums, target):\n"
            "    seen = {}\n"
            "    for i, n in enumerate(nums):\n"
            "        if target - n in seen:\n"
            "            return [seen[target - n], i]\n"
            "        seen[n] = i\n"
            "    return None\n"
        ),
        test_code=(
            "assert two_sum([2, 7, 11, 15], 9) == [0, 1]\n"
            "assert two_sum([3, 2, 4], 6) == [1, 2]\n"
            "assert two_sum([1, 2], 5) is None\n"
        ),
        entry_point="two_sum", tags=["arrays", "hashmap"], difficulty="easy",
    ),
    dict(
        task_id="is_balanced_parens",
        prompt="Write `is_balanced(s)` returning True if all brackets () [] {} in s are balanced and correctly nested.",
        golden_solution=(
            "def is_balanced(s):\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack = []\n"
            "    for ch in s:\n"
            "        if ch in '([{':\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack.pop() != pairs[ch]:\n"
            "                return False\n"
            "    return not stack\n"
        ),
        test_code=(
            "assert is_balanced('()[]{}') is True\n"
            "assert is_balanced('(]') is False\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('{[]}') is True\n"
        ),
        entry_point="is_balanced", tags=["stack", "strings"], difficulty="easy",
    ),
    dict(
        task_id="binary_search",
        prompt="Write `binary_search(arr, target)` returning the index of target in sorted arr, or -1.",
        golden_solution=(
            "def binary_search(arr, target):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
        test_code=(
            "assert binary_search([1,3,5,7,9], 7) == 3\n"
            "assert binary_search([1,3,5,7,9], 2) == -1\n"
            "assert binary_search([], 1) == -1\n"
        ),
        entry_point="binary_search", tags=["search", "arrays"], difficulty="medium",
    ),
    dict(
        task_id="longest_common_subsequence",
        prompt="Write `lcs_length(a, b)` returning the length of the longest common subsequence of strings a and b.",
        golden_solution=(
            "def lcs_length(a, b):\n"
            "    n, m = len(a), len(b)\n"
            "    dp = [[0] * (m + 1) for _ in range(n + 1)]\n"
            "    for i in range(1, n + 1):\n"
            "        for j in range(1, m + 1):\n"
            "            if a[i - 1] == b[j - 1]:\n"
            "                dp[i][j] = dp[i - 1][j - 1] + 1\n"
            "            else:\n"
            "                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])\n"
            "    return dp[n][m]\n"
        ),
        test_code=(
            "assert lcs_length('abcde', 'ace') == 3\n"
            "assert lcs_length('abc', 'abc') == 3\n"
            "assert lcs_length('abc', 'def') == 0\n"
        ),
        entry_point="lcs_length", tags=["dp", "strings"], difficulty="hard",
    ),
    dict(
        task_id="merge_intervals",
        prompt="Write `merge_intervals(intervals)` merging overlapping [start, end] intervals, returning them sorted.",
        golden_solution=(
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    intervals = sorted(intervals, key=lambda iv: iv[0])\n"
            "    merged = [intervals[0]]\n"
            "    for start, end in intervals[1:]:\n"
            "        if start <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], end)\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged\n"
        ),
        test_code=(
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([]) == []\n"
        ),
        entry_point="merge_intervals", tags=["intervals", "sorting"], difficulty="medium",
    ),
    dict(
        task_id="detect_cycle_linked_list",
        prompt=(
            "Write `has_cycle(head)` for a singly linked list of Node(val, next), "
            "returning True if the list contains a cycle, using O(1) extra space."
        ),
        golden_solution=(
            "def has_cycle(head):\n"
            "    slow = fast = head\n"
            "    while fast and fast.next:\n"
            "        slow = slow.next\n"
            "        fast = fast.next.next\n"
            "        if slow is fast:\n"
            "            return True\n"
            "    return False\n"
        ),
        test_code=(
            "class Node:\n"
            "    def __init__(self, val, nxt=None):\n"
            "        self.val = val\n"
            "        self.next = nxt\n"
            "\n"
            "a = Node(1); b = Node(2); c = Node(3)\n"
            "a.next, b.next = b, c\n"
            "assert has_cycle(a) is False\n"
            "c.next = a  # introduce a cycle\n"
            "assert has_cycle(a) is True\n"
        ),
        entry_point="has_cycle", tags=["linked-list", "two-pointer"], difficulty="medium",
    ),
    dict(
        task_id="topological_sort",
        prompt=(
            "Write `topo_sort(num_nodes, edges)` returning a valid topological ordering "
            "(list of node ids 0..num_nodes-1) given directed edges (u, v) meaning u -> v. "
            "Raise ValueError if the graph has a cycle."
        ),
        golden_solution=(
            "def topo_sort(num_nodes, edges):\n"
            "    from collections import deque\n"
            "    indeg = [0] * num_nodes\n"
            "    adj = [[] for _ in range(num_nodes)]\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = deque(i for i in range(num_nodes) if indeg[i] == 0)\n"
            "    order = []\n"
            "    while q:\n"
            "        u = q.popleft()\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                q.append(v)\n"
            "    if len(order) != num_nodes:\n"
            "        raise ValueError('cycle detected')\n"
            "    return order\n"
        ),
        test_code=(
            "order = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\n"
            "assert order.index(0) < order.index(1) < order.index(3)\n"
            "assert order.index(0) < order.index(2) < order.index(3)\n"
            "try:\n"
            "    topo_sort(2, [(0,1),(1,0)])\n"
            "    assert False, 'expected ValueError'\n"
            "except ValueError:\n"
            "    pass\n"
        ),
        entry_point="topo_sort", tags=["graph", "sorting"], difficulty="hard",
    ),
    dict(
        task_id="fizzbuzz",
        prompt="Write `fizzbuzz(n)` returning a list of strings for 1..n: 'Fizz' for multiples of 3, "
               "'Buzz' for 5, 'FizzBuzz' for both, else the number as a string.",
        golden_solution=(
            "def fizzbuzz(n):\n"
            "    out = []\n"
            "    for i in range(1, n + 1):\n"
            "        if i % 15 == 0:\n"
            "            out.append('FizzBuzz')\n"
            "        elif i % 3 == 0:\n"
            "            out.append('Fizz')\n"
            "        elif i % 5 == 0:\n"
            "            out.append('Buzz')\n"
            "        else:\n"
            "            out.append(str(i))\n"
            "    return out\n"
        ),
        test_code=(
            "assert fizzbuzz(15) == ['1','2','Fizz','4','Buzz','Fizz','7','8','Fizz','Buzz',"
            "'11','Fizz','13','14','FizzBuzz']\n"
        ),
        entry_point="fizzbuzz", tags=["basics"], difficulty="easy",
    ),
    dict(
        task_id="matrix_rotate_90",
        prompt="Write `rotate_90(matrix)` rotating an NxN matrix (list of lists) 90 degrees clockwise, in place, and returning it.",
        golden_solution=(
            "def rotate_90(matrix):\n"
            "    n = len(matrix)\n"
            "    for i in range(n):\n"
            "        for j in range(i + 1, n):\n"
            "            matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]\n"
            "    for row in matrix:\n"
            "        row.reverse()\n"
            "    return matrix\n"
        ),
        test_code=(
            "m = [[1,2,3],[4,5,6],[7,8,9]]\n"
            "assert rotate_90(m) == [[7,4,1],[8,5,2],[9,6,3]]\n"
        ),
        entry_point="rotate_90", tags=["matrix"], difficulty="medium",
    ),
    dict(
        task_id="longest_increasing_subsequence",
        prompt="Write `lis_length(nums)` returning the length of the longest strictly increasing subsequence.",
        golden_solution=(
            "import bisect\n"
            "def lis_length(nums):\n"
            "    tails = []\n"
            "    for n in nums:\n"
            "        i = bisect.bisect_left(tails, n)\n"
            "        if i == len(tails):\n"
            "            tails.append(n)\n"
            "        else:\n"
            "            tails[i] = n\n"
            "    return len(tails)\n"
        ),
        test_code=(
            "assert lis_length([10,9,2,5,3,7,101,18]) == 4\n"
            "assert lis_length([0,1,0,3,2,3]) == 4\n"
            "assert lis_length([7,7,7,7]) == 1\n"
        ),
        entry_point="lis_length", tags=["dp", "binary-search"], difficulty="hard",
    ),
    dict(
        task_id="valid_anagram",
        prompt="Write `is_anagram(s, t)` returning True if t is an anagram of s.",
        golden_solution=(
            "def is_anagram(s, t):\n"
            "    if len(s) != len(t):\n"
            "        return False\n"
            "    from collections import Counter\n"
            "    return Counter(s) == Counter(t)\n"
        ),
        test_code=(
            "assert is_anagram('anagram', 'nagaram') is True\n"
            "assert is_anagram('rat', 'car') is False\n"
        ),
        entry_point="is_anagram", tags=["strings", "hashmap"], difficulty="easy",
    ),
    # --- intentional near-duplicate of valid_anagram, reworded, to prove
    # the generic dedupe filter catches it even though the wording differs ---
    dict(
        task_id="check_anagram_pair",
        prompt="Implement `anagram_check(word_a, word_b)` which tells you whether word_b can be formed by "
               "rearranging all the letters of word_a.",
        golden_solution=(
            "def anagram_check(word_a, word_b):\n"
            "    if len(word_a) != len(word_b):\n"
            "        return False\n"
            "    from collections import Counter\n"
            "    return Counter(word_a) == Counter(word_b)\n"
        ),
        test_code=(
            "assert anagram_check('listen', 'silent') is True\n"
            "assert anagram_check('hello', 'world') is False\n"
        ),
        entry_point="anagram_check", tags=["strings", "hashmap"], difficulty="easy",
    ),
    dict(
        task_id="trapping_rain_water",
        prompt="Write `trap_rain_water(heights)` returning total units of water trapped between bars of given heights.",
        golden_solution=(
            "def trap_rain_water(heights):\n"
            "    if not heights:\n"
            "        return 0\n"
            "    n = len(heights)\n"
            "    left_max = [0] * n\n"
            "    right_max = [0] * n\n"
            "    left_max[0] = heights[0]\n"
            "    for i in range(1, n):\n"
            "        left_max[i] = max(left_max[i-1], heights[i])\n"
            "    right_max[n-1] = heights[n-1]\n"
            "    for i in range(n - 2, -1, -1):\n"
            "        right_max[i] = max(right_max[i+1], heights[i])\n"
            "    return sum(min(left_max[i], right_max[i]) - heights[i] for i in range(n))\n"
        ),
        test_code=(
            "assert trap_rain_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\n"
            "assert trap_rain_water([4,2,0,3,2,5]) == 9\n"
            "assert trap_rain_water([]) == 0\n"
        ),
        entry_point="trap_rain_water", tags=["arrays", "two-pointer"], difficulty="hard",
    ),
    dict(
        task_id="kth_largest",
        prompt="Write `kth_largest(nums, k)` returning the k-th largest element in nums (1-indexed, so k=1 is the max).",
        golden_solution=(
            "import heapq\n"
            "def kth_largest(nums, k):\n"
            "    return heapq.nlargest(k, nums)[-1]\n"
        ),
        test_code=(
            "assert kth_largest([3,2,1,5,6,4], 2) == 5\n"
            "assert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4\n"
        ),
        entry_point="kth_largest", tags=["heap"], difficulty="medium",
    ),
    dict(
        task_id="word_break",
        prompt="Write `word_break(s, word_dict)` returning True if s can be segmented into a space-separated "
               "sequence of one or more words from word_dict (a list of strings).",
        golden_solution=(
            "def word_break(s, word_dict):\n"
            "    words = set(word_dict)\n"
            "    n = len(s)\n"
            "    dp = [False] * (n + 1)\n"
            "    dp[0] = True\n"
            "    for i in range(1, n + 1):\n"
            "        for j in range(i):\n"
            "            if dp[j] and s[j:i] in words:\n"
            "                dp[i] = True\n"
            "                break\n"
            "    return dp[n]\n"
        ),
        test_code=(
            "assert word_break('leetcode', ['leet', 'code']) is True\n"
            "assert word_break('applepenapple', ['apple', 'pen']) is True\n"
            "assert word_break('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False\n"
        ),
        entry_point="word_break", tags=["dp", "strings"], difficulty="hard",
    ),
    dict(
        task_id="gcd_of_list",
        prompt="Write `gcd_of_list(nums)` returning the GCD of a list of positive integers.",
        golden_solution=(
            "import math\n"
            "from functools import reduce\n"
            "def gcd_of_list(nums):\n"
            "    return reduce(math.gcd, nums)\n"
        ),
        test_code=(
            "assert gcd_of_list([12, 8, 32]) == 4\n"
            "assert gcd_of_list([7]) == 7\n"
            "assert gcd_of_list([6, 9, 15]) == 3\n"
        ),
        entry_point="gcd_of_list", tags=["math"], difficulty="easy",
    ),
    dict(
        task_id="sliding_window_max",
        prompt="Write `sliding_window_max(nums, k)` returning the max of each sliding window of size k, in order.",
        golden_solution=(
            "from collections import deque\n"
            "def sliding_window_max(nums, k):\n"
            "    dq = deque()\n"
            "    out = []\n"
            "    for i, n in enumerate(nums):\n"
            "        while dq and nums[dq[-1]] <= n:\n"
            "            dq.pop()\n"
            "        dq.append(i)\n"
            "        if dq[0] <= i - k:\n"
            "            dq.popleft()\n"
            "        if i >= k - 1:\n"
            "            out.append(nums[dq[0]])\n"
            "    return out\n"
        ),
        test_code=(
            "assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\n"
            "assert sliding_window_max([1], 1) == [1]\n"
        ),
        entry_point="sliding_window_max", tags=["deque", "sliding-window"], difficulty="hard",
    ),
    # --- deliberate canary: a "golden" solution that is actually wrong,
    # to prove the pipeline flags bad task-bank entries instead of
    # silently shipping them as training data ---
    dict(
        task_id="_canary_broken_golden",
        prompt="(QA canary — not a real task) Write `square(x)` returning x squared.",
        golden_solution="def square(x):\n    return x + x  # deliberately wrong, for pipeline QA\n",
        test_code="assert square(4) == 16\nassert square(-3) == 9\n",
        entry_point="square", tags=["qa-canary"], difficulty="easy",
    ),
]

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "tasks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for t in TASKS:
            f.write(json.dumps(t) + "\n")
    print(f"wrote {len(TASKS)} tasks to {out}")
