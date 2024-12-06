import numpy as np
from mergesort import MergeSort  # Ensure your MergeSort class is saved as merge_sort.py

sorter = MergeSort()
random_array = np.random.randint(0, 1000, size=2**20).astype(np.int32)
sorted_array, _ = sorter.sort(random_array, mode="shared_bitonic_sort_chunked_parallel_merge")