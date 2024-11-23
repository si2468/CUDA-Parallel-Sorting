import numpy as np
from mergesort import MergeSort  # Ensure your MergeSort class is saved as merge_sort.py

def main():
    # Initialize the MergeSort object
    sorter = MergeSort()

    # Generate random arrays of various sizes
    array_sizes = [10, 100, 1000, 5000]
    for size in array_sizes:
        print(f"\nTesting array of size {size}:")
        
        # Generate a random array of integers
        random_array = np.random.randint(0, 1000, size=size)
        print(f"Original Array (first 10 elements): {random_array[:10]} ...")

        # Sort using the sequential implementation
        sorted_array, runtime = sorter.sort(random_array, mode="sequential")
        print(f"Sorted Array (first 10 elements): {sorted_array[:10]} ...")

        # Verify correctness
        if np.array_equal(sorted_array, sorted(random_array)):
            print(f"Test Passed for size {size}.")
        else:
            print(f"Test Failed for size {size}.")
        print(f"Runtime: {runtime}")

if __name__ == "__main__":
    main()
