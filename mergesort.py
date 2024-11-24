import numpy as np
from pycuda import driver, compiler, gpuarray, tools
import pycuda.autoinit
import timing
from math import ceil

MAX_THREAD_PER_BLOCK = tools.get_default_device().get_attribute(driver.device_attribute.MAX_THREADS_PER_BLOCK)

class MergeSort:
    def __init__(self):
        """
        Initialize resources or configurations for sequential and parallel merge sort.
        """
        self.version = "base"
        self.mod = self.load_module()

    def load_module(self):
        kernel = """
            __global__ void naive_odd_even_sort(int32_t* arr, int n, int parity) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx < n - 1 && idx % 2 == parity % 2) {
                    if (arr[idx] > arr[idx + 1]) {
                        int tmp = arr[idx];
                        arr[idx] = arr[idx + 1];
                        arr[idx + 1] = tmp;
                    }
                }
            }
        """
        return compiler.SourceModule(kernel)

    @timing.time_it
    def sequential_sort(self, arr):
        """
        Perform an iterative (bottom-up) merge sort on the input array.
        :param arr: List of elements to sort.
        :return: Sorted list.
        """
        n = len(arr)
        width = 1
        temp = arr.copy()
    
        while width < n:
            for i in range(0, n, 2 * width):
                # Merge two consecutive subarrays [i:i+width] and [i+width:i+2*width]
                left, right = i, min(i + width, n)
                end = min(i + 2 * width, n)
                self.merge(arr, temp, left, right, end)
    
            # Double the width for the next level
            width *= 2
    
        return arr
    
    
    def merge(self, arr, temp, left, right, end):
        """
        Merge two sorted subarrays using a temporary array.
        :param arr: Original array.
        :param temp: Temporary array used for merging.
        :param left: Starting index of the left subarray.
        :param right: Starting index of the right subarray.
        :param end: End index of the combined subarray.
        """
        i, j, k = left, right, left
    
        # Merge left and right subarrays
        while i < right and j < end:
            if arr[i] <= arr[j]:
                temp[k] = arr[i]
                i += 1
            else:
                temp[k] = arr[j]
                j += 1
            k += 1
    
        # Copy remaining elements from the left subarray
        while i < right:
            temp[k] = arr[i]
            i += 1
            k += 1
    
        # Copy remaining elements from the right subarray
        while j < end:
            temp[k] = arr[j]
            j += 1
            k += 1
    
        # Copy back the merged elements to the original array
        for i in range(left, end):
            arr[i] = temp[i]

    @timing.time_it
    def naive_parallel_sort(self, arr):
        """
        A naive parallel implementation using PyCUDA.
        """
        n = len(arr)
        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        odd_even_sort = self.mod.get_function("naive_odd_even_sort")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        for i in range(n):
            odd_even_sort(arr_d, np.int32(n), np.int32(i % 2), block=bdim, grid=gdim)

        return arr_d.get()

    @timing.time_it
    def optimized_parallel_sort(self, arr, optimization_level=1):
        """
        An optimized parallel implementation of merge sort with various levels of optimization.
        """
        raise NotImplementedError(f"Optimized parallel sort not implemented for level {optimization_level} yet.")
    
    def sort(self, arr, mode="sequential", **kwargs):
        """
        Dispatch method to call the appropriate sorting method.
        """
        if mode == "sequential":
            return self.sequential_sort(arr)
        elif mode == "naive_parallel":
            return self.naive_parallel_sort(arr)
        elif mode.startswith("optimized_parallel"):
            optimization_level = kwargs.get("level", 1)
            return self.optimized_parallel_sort(arr, optimization_level=optimization_level)
        else:
            raise ValueError(f"Unknown sorting mode: {mode}")
