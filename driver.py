import numpy as np
from sorting import Sorter

def main():
    # Initialize the Sorter object

    # Generate random arrays of various sizes
    array_powers = [4, 6, 8, 10, 12, 14, 16, 18, 20]
    array_powers = [4, 10, 12, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24]
    array_powers = [11, 21, 20, 22, 24]
    array_powers = [19, 20]
    array_powers = [26]
    array_sizes = [2 ** x for x in array_powers]
    modes = [
        "sequential", 
        "odd_even_sort_entire", 
        "chunked_odd_even_sort_with_naive_parallel_merge", 
        "shared_chunked_odd_even_sort_with_naive_parallel_merge", 
        "bitonic_sort_entire", 
        "chunked_bitonic_sort_naive_merge", 
        "chunked_bitonic_sort_chunked_merge", 
        "shared_bitonic_sort_naive_parallel_merge", 
        "shared_chunked_bitonic_sort_chunked_merge", 
        "chunked_bitonic_sort_tiled_merge", 
        "chunked_bitonic_sort_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_chunked_tiled_merge",
    ]
    modes = modes[10:]
    """modes = [
        "chunked_bitonic_sort_chunked_merge", 
        "chunked_bitonic_sort_chunked_tiled_merge",
    ]"""

    for size in array_sizes:
        print(f"\nTesting array of size {size}:")

        for mode in modes:
            print(f"\nTesting Mode {mode}\n")
            # Generate a random array of integers
            random_array = np.random.randint(0, 1000, size=size).astype(np.int32)
            #print(random_array)
            # Sort using mode

            # create new sorter with new context
            sorter = Sorter()

            (sorted_array, cuda_time), time_time = sorter.sort(random_array, mode=mode)
            #print(list(sorted_array))
            # chunk_count = 1  # Start with 1 chunk
            # for i in range(1, len(sorted_array)):
            #     if sorted_array[i] < sorted_array[i - 1]:  # If current element is smaller than previous, a new chunk starts
            #         chunk_count += 1
        
            # print( chunk_count)

            # Verify correctness
            if np.array_equal(sorted_array, sorted(random_array)):
                print(f"Test Passed for size {size} mode {mode}.")
            else:
                print(f"Test Failed for size {size} mode {mode}.")
                print(f"Original Array (first 10 elements): {random_array[:10]} ...")
                print(f"Sorted Array (first 10 elements): {sorted_array[:10]} ...")
                assert False
            print(f"overall runtime: {time_time}\ndevice time: {cuda_time}")

            # delete sorter to reset GPU between tests
            del sorter

if __name__ == "__main__":
    main()
