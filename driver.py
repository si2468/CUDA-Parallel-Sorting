import numpy as np
from sorting import Sorter
import time
import json

def save_stats(dict_stats, timestr):
    with open(f"stats/{timestr}_timestamp.json", "w") as f:
        json.dump(dict_stats, f)

def main():
    # Initialize the Sorter object

    # Generate random arrays of various sizes
    array_powers = [4, 6, 8, 10, 12, 14, 16, 18, 20]
    array_powers = [4, 10, 12, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24]
    array_powers = [11, 21, 20, 22, 24]
    array_powers = [19, 20]
    array_powers = [14]
    array_powers = [20]
    array_powers = [10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]
    array_powers = [10,11,12]
    array_powers = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    all_modes = [
        "sequential", 
        "odd_even_sort_entire", 
        "chunked_odd_even_sort_naive_merge", 
        "shared_chunked_odd_even_sort_naive_merge", 
        "bitonic_sort_entire", 
        "chunked_bitonic_sort_naive_merge", 
        "chunked_bitonic_sort_chunked_merge", 
        "shared_bitonic_sort_naive_merge", 
        "shared_chunked_bitonic_sort_chunked_merge", 
        "chunked_bitonic_sort_naive_tiled_merge", 
        "chunked_bitonic_sort_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_chunked_tiled_merge",
        "chunked_bitonic_sort_flattened_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge",
        "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_1024_tile_size",
        "shared_chunked_bitonic_sort_flattened_chunked_statictiled_merge_2048_tile_size",
        "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_4096_tile_size",
        "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_6144_tile_size",
    ]
    modes = all_modes[0:14]
    # modes = all_modes[0:1] + all_modes[14:]
    # modes = [
    #     "odd_even_sort_entire", 
    #     "chunked_bitonic_sort_chunked_tiled_merge",
    #     "shared_chunked_bitonic_sort_chunked_tiled_merge",
    #     "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge",
    # ]
    # modes = [
    #     "shared_chunked_bitonic_sort_chunked_merge",
    #     "chunked_bitonic_sort_flattened_chunked_tiled_merge",
    # ]

    test_modes = []
    powers = []
    overall_times = []
    device_times = []
    iters = 1
    verify_results = False

    timestr = time.strftime("%Y-%m-%d_%H-%M-%S")

    for power in array_powers:
        size = 2 ** power
        print(f"\nTesting array of power {power}:")

        # Generate a random array of integers
        random_array = np.random.randint(0, 1000000, size=size).astype(np.int32)
        #print(random_array)

        for mode in modes:
            # Sort using mode
            print(f"\nTesting Mode {mode}\n")

            overall_iter_runtimes = []
            device_iter_runtimes = []

            for _ in range(iters):
                # create new sorter with new context
                sorter = Sorter()

                (sorted_array, cuda_time), time_time = sorter.sort(random_array, mode=mode)
                device_iter_runtimes.append(cuda_time)
                overall_iter_runtimes.append(time_time)

                # Verify correctness
                if verify_results and not np.array_equal(sorted_array, sorted(random_array)):
                    print(f"Test Failed for size {size} mode {mode}.")
                    print(f"Original Array (first 10 elements): {random_array[:10]} ...")
                    print(f"Sorted Array (first 10 elements): {sorted_array[:10]} ...")
                    assert False
                #else:
                #   print(f"Test Passed for size {size} mode {mode}.")
                #   print(f"overall runtime: {time_time}\ndevice time: {cuda_time}")

                # delete sorter to reset GPU between tests
                del sorter

            avg_overall_time = np.mean(overall_iter_runtimes)
            avg_device_time = np.mean(device_iter_runtimes)

            #print(f"Average overall runtime: {avg_overall_time}")
            #print(f"Average device runtime: {avg_device_time}")

            test_modes.append(mode)
            powers.append(power)
            overall_times.append(avg_overall_time)
            device_times.append(avg_device_time)
        
    for idx in range(len(test_modes)):
        print(f"power {powers[idx]}, {test_modes[idx]}:\n\toverall: {overall_times[idx]}, device: {device_times[idx]}")

    dict_stats = {
        "mode": test_modes,
        "power": powers,
        "overall_time": overall_times,
        "device_time": device_times,
    }

    save_stats(dict_stats, timestr)

if __name__ == "__main__":
    main()
