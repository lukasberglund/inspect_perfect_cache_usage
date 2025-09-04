from perfect_cache_usage.hook import _int_to_chr, VALID_UNICODE_RANGES
from datrie import Trie

trie = Trie(ranges=VALID_UNICODE_RANGES)
for i in range(sum((ord(end) - ord(start) + 1) for start, end in VALID_UNICODE_RANGES)):
    # print(i, _int_to_chr(i))
    trie[_int_to_chr(i)] = True

print("done")
