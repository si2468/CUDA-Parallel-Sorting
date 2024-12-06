import numpy as np
from pycuda import driver, compiler, gpuarray, tools
import pycuda.autoinit
import timing
from time import time
from math import ceil

MAX_THREAD_PER_BLOCK = tools.get_default_device().get_attribute(driver.device_attribute.MAX_THREADS_PER_BLOCK)
MAX_SHARED_MEMORY_PER_BLOCK = tools.get_default_device().get_attribute(driver.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK)

class Sorter:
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
                
                if (m + n < k_next){
                    k_next = m + n; // edge case for above, for when next section is out of bounds 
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
            // smallest chunk_size will be 1024
            __global__ void chunked_merge_basic_kernel(int* arr, int* C, int chunk_size, int elementsPerThread, int length) {

                int elements_per_threadblock = elementsPerThread * blockDim.x;
                int threadblocks_per_chunk_pair = chunk_size * 2 / elements_per_threadblock;
                
                int chunk_pair_index = blockIdx.x / threadblocks_per_chunk_pair;
                

                // this is the start of the "A" and "B" arrays in terms of indices into the array arr
                // this was calculated by finding the number of threads before the 
                int A_chunk_start_index = elements_per_threadblock * chunk_pair_index * threadblocks_per_chunk_pair;
                int B_chunk_start_index = A_chunk_start_index + chunk_size;
                int* A = arr + A_chunk_start_index;
                int* B = arr + B_chunk_start_index;
    
                int m = chunk_size;
                int n = chunk_size;

                // this algorithm works based on the tid within the pair of arrays we are merging
                // the number of elements before can be calculated as A_chunk_start_index
                int tid = blockIdx.x * blockDim.x + threadIdx.x;
                int chunked_tid = tid - (A_chunk_start_index / elementsPerThread);

                // output start and end indices within this block of work ( 2 chunks that we are merging)
                int blocked_k_curr = chunked_tid * elementsPerThread; // blocked rank of current value in C array
                int blocked_k_next = (chunked_tid + 1) * elementsPerThread; // blocked rank of first element in next section of C array
                
                if (m + n < blocked_k_next){
                    blocked_k_next = m + n; // edge case for above, for when next section is out of bounds 
                }

                // the range of values that this thread will transfer should be in the index range (A[i_curr], A[i_next])
                // co rank expects A and B as normal arrays and K as if C was a normal array
                int blocked_i_curr = co_rank(blocked_k_curr, A, m, B, n); // co rank of current k in array A
                int blocked_i_next = co_rank(blocked_k_next, A, m, B, n); // co rank of next k in array A

                // the range of values in B array do not need to be hard searched for if we have the range in A, since i + j = k
                int blocked_j_curr = blocked_k_curr - blocked_i_curr;
                int blocked_j_next = blocked_k_next - blocked_i_next;

                // These are the indices in the global arrays, not the subarrays
                // int i_curr = A_chunk_start_index + blocked_i_curr;
                // int i_next = A_chunk_start_index + blocked_i_next;
                // int j_curr = B_chunk_start_index + blocked_j_curr;
                // int j_next = B_chunk_start_index + blocked_j_next;
                // int k_curr = A_chunk_start_index + blocked_k_curr;


                // these are the relavant pointers - ranges in the blocked A subarray, ranges in the blocked B subarray, and the rank in the global C array
                int i_curr = blocked_i_curr;
                int i_next = blocked_i_next;
                int j_curr = blocked_j_curr;
                int j_next = blocked_j_next;
                int k_curr = A_chunk_start_index + blocked_k_curr;

                //sequentially merge however many elements each thread is set to merge

                merge_sequential(&A[i_curr], i_next - i_curr, &B[j_curr], j_next - j_curr, &C[k_curr]);

            }

            __global__ void tiled_chunked_merge_kernel(int* arr, int* C, int chunk_size, int elementsPerThread, int length) {
                extern __shared__ int shm[];
                int* A_shared = shm;
                int* B_shared = shm + chunk_size;

                int tid = threadIdx.x;
                int bid = blockIdx.x;
                int threadBlockSize = blockDim.x;

                // int elements_per_threadblock = elementsPerThread * blockDim.x;
                // int threadblocks_per_chunk_pair = chunk_size * 2 / elements_per_threadblock;
                
                // int chunk_pair_index = blockIdx.x / threadblocks_per_chunk_pair;

                // this is the start of the "A" and "B" arrays in terms of indices into the array arr
                // this was calculated by finding the number of threads before the 
                // int A_chunk_start_index = elements_per_threadblock * chunk_pair_index * threadblocks_per_chunk_pair; // elementsPerThread * blockDim.x * blockIdx.x
                int A_chunk_start_index = elementsPerThread * blockDim.x * blockIdx.x;
                int B_chunk_start_index = A_chunk_start_index + chunk_size;
                int* A = arr + A_chunk_start_index;
                int* B = arr + B_chunk_start_index;
    
                // if (A_chunk_start_index >= length) return;

                int m = chunk_size;
                int n = chunk_size;

                int A_chunk_start = bid * 2 * chunk_size;
                int B_chunk_start = A_chunk_start + chunk_size;
                int C_chunk_start = A_chunk_start;

                int A_size = min(chunk_size, length - A_chunk_start);
                int B_size = min(chunk_size, length - B_chunk_start);

                // Load A and B chunks into shared memory
                if (tid < A_size)
                    A_shared[tid] = A[tid];
                if (tid < B_size)
                    B_shared[tid] = B[tid];
                __syncthreads();

                // this algorithm works based on the tid within the pair of arrays we are merging
                // the number of elements before can be calculated as A_chunk_start_index
                // int tid = blockIdx.x * blockDim.x + threadIdx.x;
                // int chunked_tid = tid - (A_chunk_start_index / elementsPerThread); // tid
                int chunked_tid = tid;

                // output start and end indices within this block of work ( 2 chunks that we are merging)
                int blocked_k_curr = chunked_tid * elementsPerThread; // blocked rank of current value in C array
                //int blocked_k_next = (chunked_tid + 1) * elementsPerThread; // blocked rank of first element in next section of C array
                int blocked_k_next = min(m + n, (chunked_tid + 1) * elementsPerThread); // blocked rank of first element in next section of C array
                
                //if (m + n < blocked_k_next){
                //    blocked_k_next = m + n; // edge case for above, for when next section is out of bounds 
                //}

                // the range of values that this thread will transfer should be in the index range (A[i_curr], A[i_next])
                // co rank expects A and B as normal arrays and K as if C was a normal array
                int blocked_i_curr = co_rank(blocked_k_curr, A_shared, m, B_shared, n); // co rank of current k in array A
                int blocked_i_next = co_rank(blocked_k_next, A_shared, m, B_shared, n); // co rank of next k in array A

                // the range of values in B array do not need to be hard searched for if we have the range in A, since i + j = k
                int blocked_j_curr = blocked_k_curr - blocked_i_curr;
                int blocked_j_next = blocked_k_next - blocked_i_next;

                // These are the indices in the global arrays, not the subarrays
                // int i_curr = A_chunk_start_index + blocked_i_curr;
                // int i_next = A_chunk_start_index + blocked_i_next;
                // int j_curr = B_chunk_start_index + blocked_j_curr;
                // int j_next = B_chunk_start_index + blocked_j_next;
                // int k_curr = A_chunk_start_index + blocked_k_curr;


                // these are the relavant pointers - ranges in the blocked A subarray, ranges in the blocked B subarray, and the rank in the global C array
                int i_curr = blocked_i_curr;
                int i_next = blocked_i_next;
                int j_curr = blocked_j_curr;
                int j_next = blocked_j_next;
                int k_curr = A_chunk_start_index + blocked_k_curr;

                //sequentially merge however many elements each thread is set to merge
                merge_sequential(&A_shared[i_curr], i_next - i_curr, &B_shared[j_curr], j_next - j_curr, &C[k_curr]);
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
                int i = 0, j = 0;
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

                int *left_ptr = temp_d + start;
                int *right_ptr = temp_d + mid;

                // Copy subarrays to temp_d
                for (int idx = tid; idx < left_size; idx += blockDim.x) {
                    left_ptr[idx] = arr_d[start + idx];
                }
                for (int idx = tid; idx < right_size; idx += blockDim.x) {
                    right_ptr[idx] = arr_d[mid + idx];
                }
                __syncthreads();

                // Merge the two subarrays back into arr_d using co_rank
                int i = 0, j = 0;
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
        """
        return compiler.SourceModule(kernel)

    @timing.time_it
    def sequential_merge_sort(self, arr):
        """
        Perform an iterative (bottom-up) merge sort on the input array 
    
        Args:
            arr (np.ndarray): The input array to be sorted. 
    
        Returns:
            np.ndarray: The sorted array, returned in device memory format.
    
        """
        arr = np.sort(arr)
        return arr, -1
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
    
        return arr, -1
    
    
    def merge(self, arr, temp, left, right, end):
        """
        Merge two sorted subarrays using a temporary array.
        Args:
            arr: Original array.
            temp: Temporary array used for merging.
            left: Starting index of the left subarray.
            right: Starting index of the right subarray.
            end: End index of the combined subarray.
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
        stats = {'elapsed':0}
        n = len(arr)

        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
        
        bitonic_sort_entire_kernel = self.mod.get_function("bitonic_sort_entire_kernel")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
    
        stage = 2
        while (stage <= n):
            stride = stage // 2
            while stride > 0:
                with timing.cuda_sync(stats):
                    bitonic_sort_entire_kernel(arr_d, np.int32(stage), np.int32(stride), block=bdim, grid=gdim)
                stride = stride // 2
            stage *= 2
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
        stats = {'elapsed':0}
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

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):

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
        stats = {'elapsed':0}
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod.get_function("chunked_bitonic_sort")
        chunked_merge_basic_kernel = self.mod.get_function("chunked_merge_basic_kernel")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):
                        
            num_threads_total = n // num_elements_per_thread
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(num_threads_total / (bdim[0])), 1, 1)

            chunked_merge_basic_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(num_elements_per_thread), np.int32(n), block=bdim, grid=gdim)
                        
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
            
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
        stats = {'elapsed':0}
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod.get_function("shared_chunked_bitonic_sort")
        chunked_merge_basic_kernel = self.mod.get_function("chunked_merge_basic_kernel")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just <size of elements in the array> bytes times elements in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):
                        
            num_threads_total = n // num_elements_per_thread
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(num_threads_total / (bdim[0])), 1, 1)
            shared_mem_size = 2 * chunk_size * arr.dtype.itemsize

            with timing.cuda_sync(stats):
                print(f"Launching kernel with bdim={bdim}, gdim={gdim}, shared memory size={shared_mem_size}")
                chunked_merge_basic_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(num_elements_per_thread), np.int32(n), block=bdim, grid=gdim)
                        
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
            
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def chunked_bitonic_sort_tiled_chunked_merge(self, arr):
        stats = {'elapsed':0}
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        chunked_bitonic_sort = self.mod.get_function("chunked_bitonic_sort")
        tiled_chunked_merge_kernel = self.mod.get_function("tiled_chunked_merge_kernel")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        with timing.cuda_sync(stats):
            chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        num_elements_per_thread = 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):
                        
            num_threads_total = n // num_elements_per_thread
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(num_threads_total / (bdim[0])), 1, 1)
            shared_mem_size = 2 * chunk_size * arr.dtype.itemsize

            with timing.cuda_sync(stats):
                #print(f"Launching kernel with bdim={bdim}, gdim={gdim}, shared memory size={shared_mem_size}")
                tiled_chunked_merge_kernel(arr_d, new_arr, np.int32(cur_chunk_size), np.int32(num_elements_per_thread), np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
                        
            driver.Context.synchronize()
            arr_d, new_arr = new_arr, arr_d
            
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2
            
        return arr_d.get(), stats['elapsed']

    # Host function to run the shared_mem bitonic sort on chunks of the array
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
        stats = {'elapsed':0}
        n = len(arr)
        chunk_size = MAX_THREAD_PER_BLOCK
        num_chunks = n // chunk_size
        if chunk_size > n:
            chunk_size = n
        bdim = (chunk_size, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)
    
        shared_chunked_bitonic_sort = self.mod.get_function("shared_chunked_bitonic_sort")
        merge_basic_kernel = self.mod.get_function("merge_basic_kernel")

        # transfer to the GPU

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        # shared memory required per thread block is just <size of elements in the array> bytes times elements in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while(num_merges > 0):            
            num_threads_total = cur_chunk_size * 2 // num_elements_per_thread
        
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(cur_chunk_size * 2/bdim[0]), 1, 1)
            for i in range(0, num_merges):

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
            
        return arr_d.get(), stats['elapsed']

    @timing.time_it
    def shared_bitonic_sort_chunked_parallel_merge(self, arr):
        stats = {'elapsed':0}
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

        # shared memory required per thread block is just 4 bytes per element in the chunk
        shared_mem_size = chunk_size * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_bitonic_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_mem_size)
        
        cur_chunk_size = chunk_size
        new_arr = gpuarray.empty(shape=(n), dtype=np.int32)

        while cur_chunk_size < n:
            #print("merge")
            num_threads_total = cur_chunk_size * 2
            bdim = (min(num_threads_total, MAX_THREAD_PER_BLOCK), 1, 1)
            gdim = (ceil(n / (2 * cur_chunk_size)), 1, 1)
            shared_mem_size = 2 * cur_chunk_size * arr.dtype.itemsize

            if shared_mem_size > MAX_SHARED_MEMORY_PER_BLOCK:
                # Use global memory kernel
                #print(f"Launching global memory kernel with bdim={bdim}, gdim={gdim}")
                with timing.cuda_sync(stats):
                    merge_parallel_global_kernel(arr_d, new_arr, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim)
            else:
                # Use shared memory kernel
                #print(f"Launching shared memory kernel with bdim={bdim}, gdim={gdim}, shared_mem_size={shared_mem_size}")
                with timing.cuda_sync(stats):
                    merge_parallel_shared_kernel(arr_d, np.int32(n), np.int32(cur_chunk_size), block=bdim, grid=gdim, shared=shared_mem_size)

            driver.Context.synchronize()
            cur_chunk_size *= 2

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
        stats = {'elapsed':0}
        n = len(arr)
        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        merge_basic_kernel = self.mod.get_function("merge_basic_kernel")
        shared_chunked_odd_even_sort = self.mod.get_function("shared_chunked_odd_even_sort")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
        shared_memory_size = bdim[0] * arr.dtype.itemsize
        with timing.cuda_sync(stats):
            shared_chunked_odd_even_sort(arr_d, np.int32(n), block=bdim, grid=gdim, shared=shared_memory_size)
        if n <= 1024:
            return arr_d.get()

        chunk_size = 1024
        num_chunks = n // chunk_size
        cur_chunk_size = chunk_size
        num_merges = num_chunks // 2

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
                
                with timing.cuda_sync(stats):
                    merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d = new_arr
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2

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
                    #print(start)
                    #print(chunk, i, i - start)
                    #print(list(arr)[start: start + chunk_size])
            if not check:
                #print("chunk", chunk, " had some issues")
                return False
        return True
            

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
        stats = {'elapsed':0}
        n = len(arr)
        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        merge_basic_kernel = self.mod.get_function("merge_basic_kernel")
        chunked_odd_even_sort = self.mod.get_function("chunked_odd_even_sort")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))
        with timing.cuda_sync(stats):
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
                
                with timing.cuda_sync(stats):
                    merge_basic_kernel(A_chunk, np.int32(cur_chunk_size), B_chunk, np.int32(cur_chunk_size), C_chunk, block=bdim, grid=gdim)
            # ensure all merges in this stage have completed before moving onto the next merge
            driver.Context.synchronize()
            arr_d = new_arr
                
            cur_chunk_size *= 2
            num_merges = num_merges // 2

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
        stats = {'elapsed':0}
        n = len(arr)
        bdim = (MAX_THREAD_PER_BLOCK, 1, 1)
        gdim = (ceil(n/bdim[0]), 1, 1)

        with timing.cuda_sync(stats):
            odd_even_sort = self.mod.get_function("naive_odd_even_sort")

        arr_d = gpuarray.to_gpu(arr.astype(np.int32))

        for i in range(n):
            with timing.cuda_sync(stats):
                odd_even_sort(arr_d, np.int32(n), np.int32(i % 2), block=bdim, grid=gdim)


        return arr_d.get(), stats['elapsed']
    
    def sort(self, arr, mode="sequential", **kwargs):
        """
        Function that calls other helper host functions, each of which will sort the input array. 
        """
        if mode == "sequential":
            return self.sequential_merge_sort(arr)
        elif mode == "odd_even_sort_entire":
            return self.odd_even_sort_entire(arr)
        elif mode == "chunked_odd_even_sort_with_naive_parallel_merge":
            return self.chunked_odd_even_sort_with_naive_parallel_merge(arr)
        elif mode == "shared_chunked_odd_even_sort_with_naive_parallel_merge":
            return self.shared_chunked_odd_even_sort_with_naive_parallel_merge(arr)
        elif mode == "bitonic_sort_entire":
            return self.bitonic_sort_entire(arr)
        elif mode == "chunked_bitonic_sort_naive_merge":
            return self.chunked_bitonic_sort_naive_merge(arr)
        elif mode == "chunked_bitonic_sort_chunked_merge":
            return self.chunked_bitonic_sort_chunked_merge(arr)
        elif mode == "shared_bitonic_sort_naive_parallel_merge":
            return self.shared_bitonic_sort_naive_parallel_merge(arr)
        elif mode == "shared_chunked_bitonic_sort_chunked_merge":
            return self.shared_chunked_bitonic_sort_chunked_merge(arr)
        elif mode == "chunked_bitonic_sort_tiled_chunked_merge":
            return self.chunked_bitonic_sort_tiled_chunked_merge(arr)
        elif mode.startswith("optimized_parallel"):
            optimization_level = kwargs.get("level", 1)
            return self.optimized_parallel_sort(arr, optimization_level=optimization_level)
        else:
            raise ValueError(f"Unknown sorting mode: {mode}")
