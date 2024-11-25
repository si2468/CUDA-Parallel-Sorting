import numpy as np
from mergesort import MergeSort  # Ensure your MergeSort class is saved as merge_sort.py

def main():
    # Initialize the MergeSort object
    sorter = MergeSort()

    # Generate random arrays of various sizes
    array_sizes = [16, 128, 1024, 4096]
    modes = ["sequential", "naive_parallel", "naive_parallel_with_naive_parallel_merge"]

    for size in array_sizes:
        print(f"\nTesting array of size {size}:")

        for mode in modes:
            # Generate a random array of integers
            random_array = np.random.randint(0, 1000, size=size)
            
            # Sort using mode
            sorted_array, runtime = sorter.sort(random_array, mode=mode)

            # Verify correctness
            if np.array_equal(sorted_array, sorted(random_array)):
                print(f"Test Passed for size {size} mode {mode}.")
            else:
                assert False, "test failed"
                print(f"Test Failed for size {size} mode {mode}.")
                print(f"Original Array (first 10 elements): {random_array[:10]} ...")
                print(f"Sorted Array (first 10 elements): {sorted_array[:10]} ...")
            print(f"Runtime: {runtime}")

if __name__ == "__main__":
    main()
