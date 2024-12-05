import numpy as np
from pycuda import driver, compiler, gpuarray, tools
import pycuda.autoinit
import timing
from math import ceil

MAX_THREAD_PER_BLOCK = tools.get_default_device().get_attribute(driver.device_attribute.MAX_THREADS_PER_BLOCK)
MAX_THREAD_PER_BLOCK = 2
MAX_SHARED_MEMORY_PER_BLOCK = tools.get_default_device().get_attribute(driver.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK)

class MergeSort:
    def __init__(self):
        """
        Initialize resources or configurations for sequential and parallel sorts.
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
            __global__ void chunked_odd_even_sort(int32_t* a, int n) {
                int tid = threadIdx.x;  // Thread index within block
                int blockStart = blockIdx.x * blockDim.x;  // Start index of the chunk for this block
                int blockSize = blockDim.x;  // Number of elements in the chunk
                
                // Ensure we don't access beyond the array bounds
                if (blockStart + tid >= n) return;
                
                // Shared memory to store the "done" flag for the block
                __shared__ bool done;
                
                do {
                    // Initialize done flag to true for each iteration
                    __syncthreads();
                    if (tid == 0) done = true;
                    __syncthreads();  // all threads should know about done variable
                    
                    // Even phase
                    if (tid % 2 == 0 && tid + 1 < blockSize && blockStart + tid + 1 < n) {
                        if (a[blockStart + tid] > a[blockStart + tid + 1]) {
                            // Swap elements
                            int temp = a[blockStart + tid];
                            a[blockStart + tid] = a[blockStart + tid + 1];
                            a[blockStart + tid + 1] = temp;
                            done = false;
                        }
                    }
                    __syncthreads();  // Synchronize threads within the block
                    
                    // Odd phase
                    if (tid % 2 == 1 && tid + 1 < blockSize && blockStart + tid + 1 < n) {
                        if (a[blockStart + tid] > a[blockStart + tid + 1]) {
                            // Swap elements
                            int temp = a[blockStart + tid];
                            a[blockStart + tid] = a[blockStart + tid + 1];
                            a[blockStart + tid + 1] = temp;
                            done = false;
                        }
                    }
                    __syncthreads();  // Synchronize threads within the block
                    
                } while (!done);  // Repeat until the chunk is sorted
            }

            __global__ void shared_chunked_odd_even_sort(int32_t* a, int n) {
                int tid = threadIdx.x;  // Thread index within block
                int blockStart = blockIdx.x * blockDim.x;  // Start index of the chunk for this block
                int blockSize = blockDim.x;  // Number of elements in the chunk
                int globalIndex = blockStart  + tid;
                
                // Ensure we don't access beyond the array bounds
                if (globalIndex >= n) return;

                // tiled shared memory approach
                extern __shared__ int sm[];
                if (globalIndex < n) {
                    sm[tid] = a[globalIndex];
                }
                __syncthreads();
                
                // Shared memory to store the "done" flag for the block
                __shared__ bool done;
                
                do {
                    __syncthreads();
                    // Initialize done flag to true for each iteration
                    if (tid == 0) done = true;
                    __syncthreads();  // all threads should know about done variable
                    
                    // Even phase
                    if (tid % 2 == 0 && tid + 1 < blockSize && blockStart + tid + 1 < n) {
                        if (sm[tid] > sm[tid + 1]) {
                            // Swap elements
                            int temp = sm[tid];
                            sm[tid] = sm[tid + 1];
                            sm[tid + 1] = temp;
                            done = false;
                        }
                    }
                    __syncthreads();  // Synchronize threads within the block
                    
                    // Odd phase
                    if (tid % 2 == 1 && tid + 1 < blockSize && blockStart + tid + 1 < n) {
                        if (sm[tid] > sm[tid + 1]) {
                            // Swap elements
                            int temp = sm[tid];
                            sm[tid] = sm[tid + 1];
                            sm[tid + 1] = temp;
                            done = false;
                        }
                    }
                    __syncthreads();  // Synchronize threads within the block
                    
                } while (!done);  // Repeat until the chunk is sorted

                if (globalIndex < n) {
                    a[globalIndex] = sm[tid];
                }
                
            }



            // function to get the input range that each thread needs to look at
            __device__ int co_rank(int k, int* A, int m, int* B, int n){
                int i = k < m ? k : m; // i = min(k, m)
                int j = k - i;
                int i_low = 0 > (k - n) ? 0 : k - n; // i_low = max(0, k - n)
                int j_low = 0 > (k - m) ? 0 : k - m; // j_low = max(0, k - m)
                int delta;
                bool active = true;
            
                while (active) {
                    if (i > 0 && j < n && A[i - 1] > B[j]) {
                        delta = ((i - i_low + 1) >> 1); // ceil((i - i_low) / 2)
                        j_low = j;
                        j = j + delta;
                        i = i - delta;
                    } else if (j > 0 && i < m && B[j - 1] >= A[i]) {
                        delta = ((j - j_low + 1) >> 1); // ceil((j - j_low) / 2)
                        i_low = i;
                        i = i + delta;
                        j = j - delta;
                    } else {
                        active = false;
                    }
                }

                return i;
            }

            __device__ void merge_sequential(int* A, int m, int* B, int n, int* C) {
                int i = 0; // A index
                int j = 0; // B Index
                int k = 0; // C Index

                // merge while we have A and B elements
                while ((i < m) && (j < n)) { 
                    if (A[i] <= B[j]) {
                        C[k] = A[i];
                        i++;
                    } else {
                        C[k] = B[j];
                        j++;
                    }
                    k++;
                }
                // remaining elements in either A or B 
                if (i == m) {
                    while (j < n) {
                        C[k] = B[j];
                        k++;
                        j++;
                    }
                } else {
                    while (i < m) {
                        C[k] = A[i];
                        k++;
                        i++;
                    }
                }
            }
            __global__ void merge_basic_kernel(int* A, int m, int* B, int n, int* C) {
                int tid = blockIdx.x * blockDim.x + threadIdx.x;
                int elementsPerThread = (m + n) / (blockDim.x * gridDim.x); // number of input elements divided by number of threads
                if ((m + n) % (blockDim.x * gridDim.x) != 0){ // edge case for if above is not completely divisible
                    elementsPerThread++;
                }

                // output start and end indices
                int k_curr = tid * elementsPerThread; // rank of current value in C array
                int k_next = (tid + 1) * elementsPerThread; // rank of first element in next section of C array
                
                if (m + n > k_next){
                    k_next = (tid + 1) * elementsPerThread; // edge case for above, for when next section is out of bounds 
                }

                // the range of values that this thread will transfer should be in the index range (A[i_curr], A[i_next])
                int i_curr = co_rank(k_curr, A, m, B, n); // co rank of current k in array A
                int i_next = co_rank(k_next, A, m, B, n); // co rank of next k in array A
                
                // the range of values in B array do not need to be hard searched for if we have the range in A, since i + j = k
                int j_curr = k_curr - i_curr;
                int j_next = k_next - i_next;
            
                merge_sequential(&A[i_curr], i_next - i_curr, &B[j_curr], j_next - j_curr, &C[k_curr]);
            }
            
            __device__ void bitonic_compare_and_swap(int* arr, int i, int j, bool ascending) {
                // Ascending direction
                if (ascending && arr[i] > arr[j]) {
                    int temp = arr[i];
                    arr[i] = arr[j];
                    arr[j] = temp;
                }
                // Descending direction
                else if (!ascending && arr[i] < arr[j]) {
                    int temp = arr[i];
                    arr[i] = arr[j];
                    arr[j] = temp;
                }
            }
            
            __global__ void bitonic_sort_entire_kernel(int* arr, int stage, int stride) {            
                int curr_index = threadIdx.x + blockDim.x * blockIdx.x;
                int other_index = curr_index ^ stride;  // XOR to find paired index with wrapping around
            
                if (other_index > curr_index) {
                    // Determine the sorting direction based on the current stage
                    bool ascending = (curr_index & stage) == 0;
            
                    // Bitonic swap depending on direction
                    bitonic_compare_and_swap(arr, curr_index, other_index, ascending);
                }
            }

            __global__ void chunked_bitonic_sort(int* arr, int n) {
                int tid = threadIdx.x;
                int chunk_size = blockDim.x;
                int chunk_start = blockIdx.x * chunk_size;
                int curr_index = chunk_start + tid;
            
                // Bitonic sort in global memory
                for (int size = 2; size <= chunk_size; size = size * 2) {
                    for (int stride = size / 2; stride > 0; stride = stride / 2) {
                        int other_index = curr_index ^ stride;  // Find other index using XOR trick to wrap around
            
                        // Ensure other index is within bounds of the chunk
                        if (other_index > curr_index) {  
                            bool ascending = (tid & size) == 0;
                            // Compare and swap based on ascending or descending order
                            bitonic_compare_and_swap(arr, curr_index, other_index, ascending);
                        }
                        __syncthreads();  // Synchronize threads after each stride
                    }
                }
            }

            __global__ void shared_chunked_bitonic_sort(int* arr, int n) {
                int tid = threadIdx.x;
                int chunk_size = blockDim.x;
                int chunk_start = blockIdx.x * chunk_size;
                int curr_index = chunk_start + tid;
            
                // tiling shared memory approach
                extern __shared__ int sm[];
                if (curr_index < n) {
                    sm[tid] = arr[curr_index];
                }
                __syncthreads();
                // Shared memory bitonic sort
                for (int size = 2; size <= blockDim.x; size = size * 2) {
                    for (int stride = size / 2; stride > 0; stride = stride / 2) {
                        int other_index = tid ^ stride; 
                        if (other_index > tid) {  
                            bool ascending = ((size & tid) == 0);
                            bitonic_compare_and_swap(sm, tid, other_index, ascending);
                        }
                        __syncthreads();
                    }
                }
                if (curr_index < n) {
                    arr[curr_index] = sm[tid];
                }
            }

            __global__ void merge_parallel_kernel_shared(int *arr_d, int n, int cur_chunk_size) {
                extern __shared__ int shared_mem[];
                int tid = threadIdx.x;
                int bid = blockIdx.x;
                int start = 2 * bid * cur_chunk_size;
                int mid = start + cur_chunk_size;
                int end = min(start + 2 * cur_chunk_size, n);

                if (start >= n) return;

                int left_size = mid - start;
                int right_size = end - mid;

                int *left_ptr = shared_mem;
                int *right_ptr = shared_mem + left_size;

                // Load left and right subarrays into shared memory
                for (int idx = tid; idx < left_size; idx += blockDim.x) {
                    left_ptr[idx] = arr_d[start + idx];
                }
                for (int idx = tid; idx < right_size; idx += blockDim.x) {
                    right_ptr[idx] = arr_d[mid + idx];
                }
                __syncthreads();

                // Merge the two subarrays back into arr_d using co_rank
                int i = 0, j = 0, k = start;
                while (i < left_size && j < right_size) {
                    int rank = co_rank(i + j, left_ptr, left_size, right_ptr, right_size);
                    if (rank < left_size && (j >= right_size || left_ptr[rank] <= right_ptr[j])) {
                        arr_d[start + i + j] = left_ptr[rank];
                        i++;
                    } else {
                        arr_d[start + i + j] = right_ptr[j];
                        j++;
                    }
                }

                // Copy any remaining elements of left_ptr
                while (i < left_size) {
                    arr_d[start + i + j] = left_ptr[i];
                    i++;
                }

                // Copy any remaining elements of right_ptr
                while (j < right_size) {
                    arr_d[start + i + j] = right_ptr[j];
                    j++;
                }
            }

            __global__ void merge_parallel_kernel_global(int *arr_d, int *temp_d, int n, int cur_chunk_size) {
                int tid = threadIdx.x;
                int bid = blockIdx.x;
                int start = 2 * bid * cur_chunk_size;
                int mid = start + cur_chunk_size;
                int end = min(start + 2 * cur_chunk_size, n);

                if (start >= n) return;

                int left_size = mid - start;
                int right_size = end - mid;

                // Debug prints
                if (tid == 0) {
                    printf("Block %d: start=%d, mid=%d, end=%d, left_size=%d, right_size=%d\\n", bid, start, mid, end, left_size, right_size);
                }

                // Merge the two subarrays into temp_d using co_rank
                int i = 0, j = 0, k = start;
                while (i < left_size && j < right_size) {
                    int rank = co_rank(i + j, arr_d + start, left_size, arr_d + mid, right_size);
                    if (rank < left_size && (j >= right_size || arr_d[start + rank] <= arr_d[mid + j])) {
                        temp_d[start + k] = arr_d[start + rank];
                        i++;
                    } else {
                        temp_d[start + k] = arr_d[mid + j];
                        j++;
                    }
                    k++;
                }

                // Copy any remaining elements of left_ptr
                while (i < left_size) {
                    temp_d[start + k] = arr_d[start + i];
                    i++;
                    k++;
                }

                // Copy any remaining elements of right_ptr
                while (j < right_size) {
                    temp_d[start + k] = arr_d[mid + j];
                    j++;
                    k++;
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

    # Host function to run the bitonic sort on the entire array
    @timing.time_it
    def bitonic_sort_entire(self, arr):
        n = len(arr)

        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        bitonic_sort_entire_kernel = self.mod.get_function("bitonic_sort_entire_kernel")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
    
        stage = 2
        while (stage <= n):
            stride = stage // 2
            while stride > 0:
                bitonic_sort_entire_kernel(arr_d, np.int32(stage), np.int32(stride), block=bdim, grid=gdim)
                stride = stride // 2
            stage *= 2
        return arr_d.get()

    # Host function to run the bitonic sort on chunks of the array
    @timing.time_it
    def bitonic_sort_chunked_naive_merge(self, arr):
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod.get_function("chunked_bitonic_sort")
        merge_basic_kernel = self.mod.get_function("merge_basic_kernel")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        #print(bdim, gdim)

        chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        num_elements_per_thread = 1

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):
            #print(num_merges)
            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):
                #print(i)

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]

                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]

                # A_chunk_ptr = int(arr_d.gpudata) + i * (2 * cur_chunk_size) * arr_d.dtype.itemsize
                # B_chunk_ptr = A_chunk_ptr + cur_chunk_size * arr_d.dtype.itemsize
                # C_chunk_ptr = int(new_arr.gpudata) + i * (2 * cur_chunk_size) * arr_d.dtype.itemsize
                
                merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
            
    
        #print(arr_d.get())
        return arr_d.get()

    # Host function to run the shared_mem bitonic sort on chunks of the array
    @timing.time_it
    def shared_bitonic_sort_chunked_naive_merge(self, arr):
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod.get_function("shared_chunked_bitonic_sort")
        merge_basic_kernel = self.mod.get_function("merge_basic_kernel")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        #print(bdim, gdim)
        # shared memory required per thread block is just 4 bytes per element in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        num_elements_per_thread = 1

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):
            #print(num_merges)
            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):
                #print(i)

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]

                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]

                # A_chunk_ptr = int(arr_d.gpudata) + i * (2 * cur_chunk_size) * arr_d.dtype.itemsize
                # B_chunk_ptr = A_chunk_ptr + cur_chunk_size * arr_d.dtype.itemsize
                # C_chunk_ptr = int(new_arr.gpudata) + i * (2 * cur_chunk_size) * arr_d.dtype.itemsize
                
                merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
            
        return arr_d.get()

    @timing.time_it
    def shared_bitonic_sort_chunked_parallel_merge(self, arr):
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod.get_function("shared_chunked_bitonic_sort")
        merge_parallel_shared_kernel = self.mod.get_function("merge_parallel_kernel_shared")
        merge_parallel_global_kernel = self.mod.get_function("merge_parallel_kernel_global")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        #print(bdim, gdim)
        # shared memory required per thread block is just 4 bytes per element in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        print("bitonic sorted array: ")
        for idx, i in enumerate(arr_d.get()):
            #if idx == MAX_THREAD_PER_BLOCK:
            #    print("\n")
            if idx % (MAX_THREAD_PER_BLOCK) == 0:
                print(",", end="")
            print(i, end=" ")
        print("\n")

        cur_chunk_size = chunk_size
        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while cur_chunk_size < n:
            #print("merge")
            num_threads_total = cur_chunk_size * 2
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(n / (2 * cur_chunk_size)), 1, 1)
            shared_mem_size = 2 * cur_chunk_size * arr.dtype.itemsize

            print(f"Launching kernel with bdim={bdim}, gdim={gdim}, shared_mem_size={shared_mem_size}")
            #merge_parallel_shared_kernel(arr_d, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim, shared=shared_mem_size)
            merge_parallel_global_kernel(arr_d, new_arr, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim)
            """if shared_mem_size > MAX_SHARED_MEMORY_PER_BLOCK:
                # Use global memory kernel
                print(f"Launching global memory kernel with bdim={bdim}, gdim={gdim}")
                merge_parallel_global_kernel(arr_d, new_arr, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim)
            else:
                # Use shared memory kernel
                print(f"Launching shared memory kernel with bdim={bdim}, gdim={gdim}, shared_mem_size={shared_mem_size}")
                merge_parallel_shared_kernel(arr_d, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim, shared=shared_mem_size)"""

            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            if (shared_mem_size > MAX_SHARED_MEMORY_PER_BLOCK):
                arr_d, new_arr = new_arr, arr_d
            #assert np.array_equal(arr_d[:2*cur_chunk_size], sorted(arr_d[:2*cur_chunk_size])), "first chunk not sorted"
            print("merge: ")
            for idx, i in enumerate(arr_d.get()):
                if idx % (2 * MAX_THREAD_PER_BLOCK) == 0:
                    print(",", end="")
                print(i, end=" ")
            print("\n")
            cur_chunk_size *= 2

        print("\n\nfinal sorted array")
        for idx, i in enumerate(arr_d.get()):
            if idx == 1024:
                print("\n")
            print(i, end=" ")
        print("\n")
        return arr_d.get()

    @timing.time_it
    def shared_chunked_odd_even_sort_with_naive_parallel_merge(self, arr):
        """
        Shared-memory optimized chunked odd even sort with a naive parallel merge.
        """
        n = len(arr)
        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        merge_basic_kernel = self.mod.get_function("merge_basic_kernel")
        shared_chunked_odd_even_sort = self.mod.get_function("shared_chunked_odd_even_sort")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
        shared_memory_size = bdim[0] * arr.dtype.itemsize
        shared_chunked_odd_even_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_memory_size)
        if n <= 1024:
            return arr_d.get()

        chunk_size = 1024
        num_chunks = n // chunk_size
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        num_elements_per_thread = 1

        while(num_merges > 0):
            #print(num_merges)
            new_arr = gpuarray.empty(shape=(n), dtype=np.int32)
            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]

                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                
                merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d = new_arr
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2

        return arr_d.get()

    def are_chunks_sorted(self, arr, chunk_size=1024):

        num_chunks = len(arr) // chunk_size

        for chunk in range(num_chunks):

            start = chunk * chunk_size
            check = True
            for i in range(start + 1, start + chunk_size):
                if arr[i] < arr[i - 1]:
                    check = False
                    print(start)
                    print(chunk, i, i - start)
                    #print(list(arr)[start: start + chunk_size])
            if not check:
                print("chunk", chunk, " had some issues")
        return True
            

    @timing.time_it
    def chunked_odd_even_sort_with_naive_parallel_merge(self, arr):
        """
        A naive parallel implementation using PyCUDA.
        """
        n = len(arr)
        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        merge_basic_kernel = self.mod.get_function("merge_basic_kernel")
        chunked_odd_even_sort = self.mod.get_function("chunked_odd_even_sort")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
        chunked_odd_even_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        if n <= 1024:
            return arr_d.get()

        chunk_size = 1024
        num_chunks = n // chunk_size
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        num_elements_per_thread = 1

        while(num_merges > 0):
            #print(num_merges)
            new_arr = gpuarray.empty(shape=(n), dtype=np.int32)
            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):

                A_chunk = arr_d[i * (2 * cur_chunk_size) : i * (2 * cur_chunk_size) + chunk_size]
                B_chunk = arr_d[i * (2 * cur_chunk_size) + cur_chunk_size : i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]

                C_chunk = new_arr[i * (2 * cur_chunk_size): i * (2 * cur_chunk_size) + cur_chunk_size + cur_chunk_size]
                
                merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d = new_arr
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2

        return arr_d.get()
    
    @timing.time_it
    def odd_even_sort_entire(self, arr):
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
        elif mode == "odd_even_sort_entire":
            return self.odd_even_sort_entire(arr)
        elif mode == "chunked_odd_even_sort_with_naive_parallel_merge":
            return self.chunked_odd_even_sort_with_naive_parallel_merge(arr)
        elif mode == "shared_chunked_odd_even_sort_with_naive_parallel_merge":
            return self.shared_chunked_odd_even_sort_with_naive_parallel_merge(arr)
        elif mode == "bitonic_sort_entire":
            return self.bitonic_sort_entire(arr)
        elif mode == "bitonic_sort_chunked_naive_merge":
            return self.bitonic_sort_chunked_naive_merge(arr)
        elif mode == "shared_bitonic_sort_chunked_naive_merge":
            return self.shared_bitonic_sort_chunked_naive_merge(arr)
        elif mode == "shared_bitonic_sort_chunked_parallel_merge":
            return self.shared_bitonic_sort_chunked_parallel_merge(arr)
        elif mode.startswith("optimized_parallel"):
            optimization_level = kwargs.get("level", 1)
            return self.optimized_parallel_sort(arr, optimization_level=optimization_level)
        else:
            raise ValueError(f"Unknown sorting mode: {mode}")
