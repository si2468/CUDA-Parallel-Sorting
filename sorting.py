## Sorting.py defines the Sorter() object, containing various host functions that may interact with the GPU using the PyCUDA interface.

import numpy as np
from pycuda import driver, compiler, gpuarray, tools
import pycuda.autoinit
import timing
from math import ceil

MAX_THREAD_PER_BLOCK = tools.get_default_device().get_attribute(driver.device_attribute.MAX_THREADS_PER_BLOCK)
MAX_SHARED_MEMORY_PER_BLOCK = tools.get_default_device().get_attribute(driver.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK)
DUMMY_VALUE = ([], -1)

class Sorter:
    def __init__(self):
        """
        Initialize kernels for Merge.
        """
        # compile the modules for all the kernels needed
        self.context = driver.Device(0).make_context()
        self.mod_merge = self.load_merge()
        self.mod_odd_even = self.load_odd_even_sort()
        self.mod_bitonic = self.load_bitonic_sort()
    
    def __del__(self):
        """
        Destructor to reset the CUDA device.
        """
        try:
            # Pop the context and reset the device
            self.context.pop()
        except Exception as e:
            print(f"Error during CUDA reset: {e}")

    # Helper function to load module containing merge kernels
    def load_merge(self):
        with open("merge.cu", "r") as f:
            kernel = f.read()
        return compiler.SourceModule(kernel)

    # Helper function to load module containing odd-even sorting kernels
    def load_odd_even_sort(self):
        with open("odd_even_sort.cu", "r") as f:
            kernel = f.read()
        return compiler.SourceModule(kernel)
    
    # Helper function to load module containing bitonic sorting kernels
    def load_bitonic_sort(self):
        with open("bitonic_sort.cu", "r") as f:
            kernel = f.read()
        return compiler.SourceModule(kernel)

    # Host function to perform numpy mergesort on the CPU
    @timing.time_it
    def sequential_merge_sort(self, arr):
        """
        Perform a sequential numpy merge sort on the input array 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        """

        # perform sequnetial numpy mergesort
        arr = np.sort(arr, kind="mergesort")

        # no cuda stats to define, return -1 for that option
        return arr, -1


    # Host function to run the bitonic sort on the entire array
    @timing.time_it
    def bitonic_sort_entire(self, arr):
        """
        Perform a bitonic sort on the entire array using CUDA global memory, 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
        
        bitonic_sort_entire = self.mod_bitonic.get_function("bitonic_sort_entire")

        # send array to GPU

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # bitonic sort algorithm in stages
        stage = 2
        while (stage <= n):
            stride = stage // 2
            while stride > 0:
                with timing.cuda_sync(stats):
                    bitonic_sort_entire(arr_d, np.int32(stage), np.int32(stride), block=bdim, grid=gdim)
                stride = stride // 2
            stage *= 2

        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    # Host function to run the bitonic sort on chunks of the array
    @timing.time_it
    def chunked_bitonic_sort_naive_merge(self, arr, num_elements_per_thread = 1):
        """
        Perform a bitonic sort on the given array using CUDA global memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The parallel merge here is performed by merging two chunks at a time
        (each merge is in parallel). However, the merge operations are 
        invoked sequentially from the host, using slices of the gpuarray.
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod_bitonic.get_function("chunked_bitonic_sort")
        merge_basic_kernel = self.mod_merge.get_function("merge_basic_kernel")

        # send array to GPU

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        # naive parallel merging algorithm
        # Merge pairs of chunks at each phase by kicking off kernels from the host sequentially
        # Move onto the next phase once all merges are complete (enforced by a synchronization between CPU and GPU)
        # stop when there are no more merges to complete

        while(num_merges > 0):            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):

                # slice chunks of array and kick off merges sequentially

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                
                with timing.cuda_sync(stats):
                    merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
            cur_chunk_size *= 2
            num_merges = num_merges // 2

        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    # Host function to run the bitonic sort on chunks of the array, with a chunked merge
    @timing.time_it
    def chunked_bitonic_sort_chunked_merge(self, arr, num_elements_per_thread=1):
        """
        Perform a bitonic sort on the given array using CUDA global memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The parallel merge here is performed by merging two chunks at a time
        (each merge is in parallel). Additionally, all merges of the same 
        size are performed in parallel with one kernel invocation. 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod_bitonic.get_function("chunked_bitonic_sort")
        chunked_merge_basic_kernel = self.mod_merge.get_function("chunked_merge_basic_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        # chunked parallel merging algorithm
        # Merge pairs of chunks at each phase by kicking off one kernel to merge all pairs in a phase at once
        # Move onto the next phase once all merges are complete (enforced by a synchronization between CPU and GPU)
        # stop when there are no more merges to complete

        while(num_merges > 0):
                        
            num_threads_total = n // num_elements_per_thread
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(num_threads_total / (bdim[0])), 1, 1)

            with timing.cuda_sync(stats):
                chunked_merge_basic_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(num_elements_per_thread), np.int32(n), block=bdim, grid=gdim)
                        
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats["elapsed"]

    # Host function to run the bitonic sort on chunks of the array, with a chunked merge
    @timing.time_it
    def shared_chunked_bitonic_sort_chunked_merge(self, arr, num_elements_per_thread=1):
        """
        Perform a bitonic sort on the given array using CUDA shared memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The parallel merge here is performed by merging two chunks at a time
        (each merge is in parallel). Additionally, all merges of the same 
        size are performed in parallel with one kernel invocation. 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod_bitonic.get_function("shared_chunked_bitonic_sort")
        chunked_merge_basic_kernel = self.mod_merge.get_function("chunked_merge_basic_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just <size of elements in the array> bytes times elements in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        # chunked parallel merging algorithm
        # Merge pairs of chunks at each phase by kicking off one kernel to merge all pairs in a phase at once
        # Move onto the next phase once all merges are complete (enforced by a synchronization between CPU and GPU)
        # stop when there are no more merges to complete

        while(num_merges > 0):
                        
            num_threads_total = n // num_elements_per_thread
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(num_threads_total / (bdim[0])), 1, 1)

            with timing.cuda_sync(stats):
                chunked_merge_basic_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(num_elements_per_thread), np.int32(n), block=bdim, grid=gdim)
                        
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU 
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def chunked_bitonic_sort_tiled_merge(self, arr):
        """
        Perform a bitonic sort on the given array using CUDA global memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The tiled merge here is performed by merging two chunks at a time
        (each merge is in parallel). However, the merge operations are 
        invoked sequentially from the host, using offsets into the gpuarray.
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod_bitonic.get_function("chunked_bitonic_sort")
        tiled_merge_kernel = self.mod_merge.get_function("tiled_merge_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size # size of the chunks being merged
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        # tiled algorithm with shared memory
        while(num_merges > 0):
            for arr_offset in range(0, n, 2 * cur_chunk_size):
                # shared memory used for tiling
                shared_mem_size = min(2 * cur_chunk_size * arr.dtype.itemsize, MAX_SHARED_MEMORY_PER_BLOCK)
                tile_size = shared_mem_size // (2 * arr.dtype.itemsize)

                num_threads_total = cur_chunk_size * 2
                bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
                gdim = (ceil(num_threads_total / (bdim[0])), 1, 1)
                
                with timing.cuda_sync(stats):
                    tiled_merge_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(tile_size), np.int32(arr_offset), block=bdim, grid=gdim, shared=shared_mem_size)

            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
        
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def chunked_bitonic_sort_chunked_tiled_merge(self, arr):
        """
        Perform a bitonic sort on the given array using CUDA global memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The tiled merge here is performed by merging two chunks at a time
        (each merge is in parallel). Additionally, all merges of the same 
        size are performed in parallel with one kernel invocation using gridDim. 
    
        **Note**: max array size = 2^26 because gridDim.y exceeds device 
        limit of 65535 with 2^27 elements.

        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # This function is not feasible at array sizes larger than 2 ** 26 due to shared memory issues. 
        if (len(arr) > 2**26):
            return DUMMY_VALUE
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod_bitonic.get_function("chunked_bitonic_sort")
        chunked_tiled_merge_kernel = self.mod_merge.get_function("chunked_tiled_merge_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size # size of the chunks being merged
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        # tiled merge algorithm
        while(num_merges > 0):
            # shared memory used for tiling
            shared_mem_size = min(2 * cur_chunk_size * arr.dtype.itemsize, MAX_SHARED_MEMORY_PER_BLOCK)
            tile_size = shared_mem_size // (2 * arr.dtype.itemsize)

            pair_size = cur_chunk_size * 2
            bdim = (min(pair_size, MAX_THREAD_PER_BLOCK), 1, 1)
            # grid.x: blocks needed such that pair fits in shared memory
            # grid.y: number of pairs
            gdim = (ceil(pair_size / tile_size), num_merges, 1)

            with timing.cuda_sync(stats):
                chunked_tiled_merge_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(tile_size), block=bdim, grid=gdim, shared=shared_mem_size)
                
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d

            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def shared_chunked_bitonic_sort_chunked_tiled_merge(self, arr):
        """
        Perform a bitonic sort on the given array using CUDA shared memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The tiled merge here is performed by merging two chunks at a time
        (each merge is in parallel). Additionally, all merges of the same 
        size are performed in parallel with one kernel invocation using gridDim. 
    
        **Note**: max array size = 2^26 because gridDim.y exceeds device 
        limit of 65535 with 2^27 elements.
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # This function is not feasible at array sizes larger than 2 ** 26 due to shared memory issues. 
        if (len(arr) > 2**26):
            return DUMMY_VALUE
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod_bitonic.get_function("shared_chunked_bitonic_sort")
        chunked_tiled_merge_kernel = self.mod_merge.get_function("chunked_tiled_merge_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just <size of elements in the array> bytes times elements in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size # size of the chunks being merged
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        # Tiled merge algorithm
        while(num_merges > 0):
            # shared memory used for tiling
            shared_mem_size = min(2 * cur_chunk_size * arr.dtype.itemsize, MAX_SHARED_MEMORY_PER_BLOCK)
            tile_size = shared_mem_size // (2 * arr.dtype.itemsize)

            pair_size = cur_chunk_size * 2
            bdim = (min(pair_size, MAX_THREAD_PER_BLOCK), 1, 1)
            # grid.x: blocks needed such that pair fits in shared memory
            # grid.y: number of pairs
            gdim = (ceil(pair_size / tile_size), num_merges, 1)

            with timing.cuda_sync(stats):
                chunked_tiled_merge_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(tile_size), block=bdim, grid=gdim, shared=shared_mem_size)
                
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d

            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def chunked_bitonic_sort_flattened_chunked_tiled_merge(self, arr):
        """
        Perform a bitonic sort on the given array using CUDA global memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The tiled merge here is performed by merging two chunks at a time
        (each merge is in parallel). Additionally, all merges of the same 
        size are performed in parallel with one kernel invocation using a 
        flattened index scheme. 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod_bitonic.get_function("chunked_bitonic_sort")
        flattened_chunked_tiled_merge_kernel = self.mod_merge.get_function("flattened_chunked_tiled_merge_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)

        cur_chunk_size = chunk_size # size of the chunks being merged
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):
            # dynamic shared memory size
            shared_mem_size = min(2 * cur_chunk_size * arr.dtype.itemsize, MAX_SHARED_MEMORY_PER_BLOCK)
            tile_size = shared_mem_size // (2 * arr.dtype.itemsize)

            # ensure there are enough blocks per pair to cover pair size
            blocks_per_pair = ceil(2 * cur_chunk_size / tile_size)
            total_blocks = num_merges * blocks_per_pair

            # map one thread per output element
            threads_per_block = min(tile_size, MAX_THREAD_PER_BLOCK)

            bdim = (threads_per_block, 1, 1)
            gdim = (total_blocks, 1, 1)

            with timing.cuda_sync(stats):
                flattened_chunked_tiled_merge_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(tile_size), np.int32(blocks_per_pair), block=bdim, grid=gdim, shared=shared_mem_size)
                
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d

            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge(self, arr, tile_size):
        """
        Perform a bitonic sort on the given array using CUDA shared memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The tiled merge here is performed by merging two chunks at a time
        using a static tile size (each merge is in parallel). Additionally, 
        all merges of the same size are performed in parallel with one kernel 
        invocation using a flattened index scheme. 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod_bitonic.get_function("shared_chunked_bitonic_sort")
        flattened_chunked_tiled_merge_kernel = self.mod_merge.get_function("flattened_chunked_tiled_merge_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just <size of elements in the array> bytes times elements in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)

        cur_chunk_size = chunk_size # size of the chunks being merged
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)
        shared_mem_size = tile_size * 2 * arr.dtype.itemsize

        # flattened tiled algorithm
        while(num_merges > 0):
            # ensure there are enough blocks per pair to cover chunk size
            blocks_per_pair = ceil(2 * cur_chunk_size / tile_size)
            total_blocks = num_merges * blocks_per_pair

            # map one thread per output element
            threads_per_block = min(tile_size, MAX_THREAD_PER_BLOCK)

            bdim = (threads_per_block, 1, 1)
            gdim = (total_blocks, 1, 1)

            with timing.cuda_sync(stats):
                flattened_chunked_tiled_merge_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(tile_size), np.int32(blocks_per_pair), block=bdim, grid=gdim, shared=shared_mem_size)
                
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d

            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def shared_chunked_bitonic_sort_flattened_chunked_tiled_merge(self, arr):
        """
        Perform a bitonic sort on the given array using CUDA shared memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The tiled merge here is performed by merging two chunks at a time
        using maximum device shared memory (each merge is in parallel). 
        Additionally, all merges of the same size are performed in parallel 
        with one kernel invocation using a flattened index scheme. 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod_bitonic.get_function("shared_chunked_bitonic_sort")
        flattened_chunked_tiled_merge_kernel = self.mod_merge.get_function("flattened_chunked_tiled_merge_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just <size of elements in the array> bytes times elements in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)

        cur_chunk_size = chunk_size # size of the chunks being merged
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        shared_mem_size = MAX_SHARED_MEMORY_PER_BLOCK
        tile_size = shared_mem_size // (2 * arr.dtype.itemsize)

        # flattened tiled algorithm
        while(num_merges > 0):
            # ensure there are enough blocks per pair to cover chunk size
            blocks_per_pair = ceil(2 * cur_chunk_size / tile_size)
            total_blocks = num_merges * blocks_per_pair

            # map one thread per output element
            threads_per_block = min(tile_size, MAX_THREAD_PER_BLOCK)

            bdim = (threads_per_block, 1, 1)
            gdim = (total_blocks, 1, 1)

            with timing.cuda_sync(stats):
                flattened_chunked_tiled_merge_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(tile_size), np.int32(blocks_per_pair), block=bdim, grid=gdim, shared=shared_mem_size)
                
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d

            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def shared_bitonic_sort_naive_parallel_merge(self, arr, num_elements_per_thread=1):
        """
        Perform a bitonic sort on the given array using CUDA shared memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The parallel merge here is performed by merging two chunks at a time
        (each merge is in parallel). However, the merge operations are 
        invoked sequentially from the host, using slices of the gpuarray.
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        Notes:
            - The input array size must be a power of 2 for the bitonic sort to 
              work correctly. Ensure appropriate padding if the input size does 
              not meet this requirement.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod_bitonic.get_function("shared_chunked_bitonic_sort")
        merge_basic_kernel = self.mod_merge.get_function("merge_basic_kernel")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just <size of elements in the array> bytes times elements in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        # naive parallel merging algorithm
        # Merge pairs of chunks at each phase by kicking off kernels from the host sequentially
        # Move onto the next phase once all merges are complete (enforced by a synchronization between CPU and GPU)
        # stop when there are no more merges to complete
        while(num_merges > 0):            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):
                
                # slice chunks of array and kick off merges sequentially

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                
                with timing.cuda_sync(stats):
                    merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def shared_bitonic_sort_chunked_parallel_merge(self, arr):
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        if chunk_size > n:
            chunk_size = n

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod_bitonic.get_function("shared_chunked_bitonic_sort")
        merge_parallel_shared_kernel = self.mod_merge.get_function("merge_parallel_kernel_shared")
        merge_parallel_global_kernel = self.mod_merge.get_function("merge_parallel_kernel_global")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just 4 bytes per element in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size
        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while cur_chunk_size < n:
            num_threads_total = cur_chunk_size * 2
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(n / (2 * cur_chunk_size)), 1, 1)
            shared_mem_size = 2 * cur_chunk_size * arr.dtype.itemsize

            if shared_mem_size > MAX_SHARED_MEMORY_PER_BLOCK:
                # Use global memory kernel
                with timing.cuda_sync(stats):
                    merge_parallel_global_kernel(arr_d, new_arr, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim)
            else:
                # Use shared memory kernel
                with timing.cuda_sync(stats):
                    merge_parallel_shared_kernel(arr_d, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim, shared=shared_mem_size)

            driver.Context.synchronize()
            cur_chunk_size *= 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def shared_chunked_odd_even_sort_with_naive_parallel_merge(self, arr, num_elements_per_thread = 1):
        """
        Perform an odd-even sort on the given array using CUDA shared memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The parallel merge here is performed by merging two chunks at a time
        (each merge is in parallel). However, the merge operations are 
        invoked sequentially from the host, using slices of the gpuarray.
    
        Args:
            arr (np.ndarray): The input array to be sorted.
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        merge_basic_kernel = self.mod_merge.get_function("merge_basic_kernel")
        shared_chunked_odd_even_sort = self.mod_odd_even.get_function("shared_chunked_odd_even_sort")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
        shared_memory_size = bdim[0] * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_odd_even_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_memory_size)

        chunk_size = 1024
        num_chunks = n // chunk_size
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        # naive parallel merging algorithm
        # Merge pairs of chunks at each phase by kicking off kernels from the host sequentially
        # Move onto the next phase once all merges are complete (enforced by a synchronization between CPU and GPU)
        # stop when there are no more merges to complete

        while(num_merges > 0):
            new_arr = gpuarray.empty(shape=(n), dtype=np.int32)
            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):

                # slice chunks of array and kick off merges sequentially

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                
                with timing.cuda_sync(stats):
                    merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d = new_arr
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']

    def are_chunks_sorted(self, arr, chunk_size=1024):
        """
        Helper function to determine if chunks of size <chunk_size> are sorted within the array
        """

        num_chunks = len(arr) // chunk_size

        for chunk in range(num_chunks):

            start = chunk * chunk_size
            check = True
            for i in range(start + 1, start + chunk_size):
                if arr[i] < arr[i - 1]:
                    check = False
            if not check:
                return False
        return True

    def print_chunks(self, arr, chunk_size):
        """
        Helper function to print chunks of size <chunk_size> in the array
        """
        num_chunks = len(arr) // chunk_size

        for chunk in range(num_chunks):
            start = chunk * chunk_size
            print(arr[start: start + chunk_size])
            

    @timing.time_it
    def chunked_odd_even_sort_with_naive_parallel_merge(self, arr, num_elements_per_thread = 1):
        """
        Perform an odd-even sort on the given array using CUDA global memory, 
        sorting chunks of size <threadblock_size> and utilizing a version
        of a parallel merge to sort the entire array.
    
        The parallel merge here is performed by merging two chunks at a time
        (each merge is in parallel). However, the merge operations are 
        invoked sequentially from the host, using slices of the gpuarray.
    
        Args:
            arr (np.ndarray): The input array to be sorted.
            num_elements_per_thread (int, optional): The number of output elements  
                              each thread is responsible for processing. Default is 1.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        """
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock
        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        merge_basic_kernel = self.mod_merge.get_function("merge_basic_kernel")
        chunked_odd_even_sort = self.mod_odd_even.get_function("chunked_odd_even_sort")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
        with timing.cuda_sync(stats):
            chunked_odd_even_sort(arr_d, np.int32(n), block=bdim, grid=gdim)

        chunk_size = 1024
        num_chunks = n // chunk_size
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        num_elements_per_thread = 1

        # naive parallel merging algorithm
        # Merge pairs of chunks at each phase by kicking off kernels from the host sequentially
        # Move onto the next phase once all merges are complete (enforced by a synchronization between CPU and GPU)
        # stop when there are no more merges to complete

        while(num_merges > 0):
            new_arr = gpuarray.empty(shape=(n), dtype=np.int32)
            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):

                # slice chunks of array and kick off merges sequentially

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                
                with timing.cuda_sync(stats):
                    merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d = new_arr
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
        # receive array from GPU
        return arr_d.get(), stats['elapsed']
    
    @timing.time_it
    def odd_even_sort_entire(self, arr):

        """
        Perform an odd-even sort on the given array using CUDA global memory.
    
        Args:
            arr (np.ndarray): The input array to be sorted.
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        """

        #  Design decision to not return values for this function for array sizes larger than 2 ** 20 due to large waiting times. 
        # This condition can be turned off, but for large array sizes, this function is not time-efficient. 
        if (len(arr) > 2**20):
            return DUMMY_VALUE
        # stats to get the CUDA timings
        stats = {'elapsed':0}
        n = len(arr)

        # set the number of threads = to the number of elements in the input array
        # set number of threadblocks correspondingly given the limitations on threads per threadblock

        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        odd_even_sort = self.mod_odd_even.get_function("odd_even_sort_entire")

        # send array to GPU
        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # odd even sorting algorithm
        for i in range(n):
            with timing.cuda_sync(stats):
                odd_even_sort(arr_d, np.int32(n), np.int32(i % 2), block=bdim, grid=gdim)

        # receive array from GPU
        return arr_d.get(), stats['elapsed']
    
    def sort(self, arr, mode="sequential"):
        """
        Function that calls other helper host functions, each of which will sort the input array. 
        """
        if mode == "sequential":
            return self.sequential_merge_sort(arr)
        elif mode == "odd_even_sort_entire":
            return self.odd_even_sort_entire(arr)
        elif mode == "chunked_odd_even_sort_naive_merge":
            return self.chunked_odd_even_sort_with_naive_parallel_merge(arr)
        elif mode == "shared_chunked_odd_even_sort_naive_merge":
            return self.shared_chunked_odd_even_sort_with_naive_parallel_merge(arr)
        elif mode == "bitonic_sort_entire":
            return self.bitonic_sort_entire(arr)
        elif mode == "chunked_bitonic_sort_naive_merge":
            return self.chunked_bitonic_sort_naive_merge(arr)
        elif mode == "chunked_bitonic_sort_chunked_merge":
            return self.chunked_bitonic_sort_chunked_merge(arr)
        elif mode == "shared_bitonic_sort_naive_merge":
            return self.shared_bitonic_sort_naive_parallel_merge(arr)
        elif mode == "shared_chunked_bitonic_sort_chunked_merge":
            return self.shared_chunked_bitonic_sort_chunked_merge(arr)
        elif mode == "chunked_bitonic_sort_naive_tiled_merge":
            return self.chunked_bitonic_sort_tiled_merge(arr)
        elif mode == "chunked_bitonic_sort_chunked_tiled_merge":
            return self.chunked_bitonic_sort_chunked_tiled_merge(arr)
        elif mode == "shared_chunked_bitonic_sort_chunked_tiled_merge":
            return self.shared_chunked_bitonic_sort_chunked_tiled_merge(arr)
        elif mode == "chunked_bitonic_sort_flattened_chunked_tiled_merge":
            return self.chunked_bitonic_sort_flattened_chunked_tiled_merge(arr)
        elif mode == "shared_chunked_bitonic_sort_flattened_chunked_tiled_merge":
            return self.shared_chunked_bitonic_sort_flattened_chunked_tiled_merge(arr)
        elif mode == "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_1024_tile_size":
            return self.shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge(arr, tile_size=1024)
        elif mode == "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_2048_tile_size":
            return self.shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge(arr, tile_size=2048)
        elif mode == "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_4096_tile_size":
            return self.shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge(arr, tile_size=4096)
        elif mode == "shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge_6144_tile_size":
            return self.shared_chunked_bitonic_sort_flattened_chunked_static_tiled_merge(arr, tile_size=6144)
        else:
            raise ValueError(f"Unknown sorting mode: {mode}")
