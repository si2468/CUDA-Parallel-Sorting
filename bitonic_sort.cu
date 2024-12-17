__device__ void bitonic_compare_and_swap(int* arr, int i, int j, bool ascending) {
    /**
     * Perform a compare-and-swap operation on two elements in the array.
     *
     * Parameters:
     * - arr: Pointer to the array to be sorted.
     * - i: Index of the first element in the array.
     * - j: Index of the second element in the array.
     * - ascending: Boolean flag indicating sorting direction (true for ascending, false for descending).
     *
     * Description:
     * - In ascending mode, if the element at index `i` is greater than the element at `j`, their values are swapped.
     * - In descending mode, if the element at index `i` is less than the element at `j`, their values are swapped.
     */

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

__global__ void bitonic_sort_entire(int* arr, int stage, int stride) {
    /**
     * Perform a step of the bitonic sort algorithm on the entire array.
     *
     * Parameters:
     * - arr: Pointer to the array to be sorted (in global memory).
     * - stage: Current stage of the bitonic sort, determining the sorting direction.
     * - stride: Current stride for comparisons within the bitonic network.
     *
     * Description:
     * - Each thread calculates its index (`curr_index`) and its paired index (`other_index`) using an XOR operation.
     * - The sorting direction is determined based on the current stage and thread index.
     * - Threads perform a compare-and-swap operation with their paired indices if the sorting condition is met.
     */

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
    /**
     * Perform a chunked bitonic sort on an array using global memory.
     *
     * Parameters:
     * - arr: Pointer to the array to be sorted (in global memory).
     * - n: Total size of the array.
     *
     * Description:
     * - The array is divided into chunks, with each thread block handling one chunk.
     * - Threads within a block sort their chunk using the bitonic sort algorithm.
     * - Sorting is performed in-place in global memory.
     * - Synchronization between threads is achieved using `__syncthreads()` after each stride.
     */

    int tid = threadIdx.x;  // Thread ID within the block
    int chunk_size = blockDim.x;  // Size of the chunk handled by each block
    int chunk_start = blockIdx.x * chunk_size;  // Starting index of the chunk
    int curr_index = chunk_start + tid;  // Current thread's index in the array

    // Bitonic sort in global memory
    for (int size = 2; size <= chunk_size; size = size * 2) {
        for (int stride = size / 2; stride > 0; stride = stride / 2) {
            int other_index = curr_index ^ stride;  // Find other index using XOR trick to wrap around

            // Ensure other index is within bounds of the chunk
            if (other_index > curr_index) {  
                bool ascending = (tid & size) == 0;  // Ascending or descending direction

                // Compare and swap based on ascending or descending order
                bitonic_compare_and_swap(arr, curr_index, other_index, ascending);
            }
            __syncthreads();  // Synchronize threads after each stride
        }
    }
}

__global__ void shared_chunked_bitonic_sort(int* arr, int n) {
    /**
     * Perform a chunked bitonic sort using shared memory for increased efficiency.
     *
     * Parameters:
     * - arr: Pointer to the array to be sorted (in global memory).
     * - n: Total size of the array.
     *
     * Description:
     * - Each thread block sorts a chunk of the array, loading it into shared memory.
     * - Bitonic sort is performed entirely in shared memory to reduce global memory access overhead.
     * - After sorting, the sorted chunk is written back to global memory.
     * - Synchronization between threads is achieved using `__syncthreads()` after each stride.
     */

    int tid = threadIdx.x;  // Thread ID within the block
    int chunk_size = blockDim.x;  // Size of the chunk handled by each block
    int chunk_start = blockIdx.x * chunk_size;  // Starting index of the chunk
    int curr_index = chunk_start + tid;  // Current thread's index in the array

    // Allocate shared memory for the chunk
    extern __shared__ int sm[];

    // Load chunk into shared memory if within bounds
    if (curr_index < n) {
        sm[tid] = arr[curr_index];
    }
    __syncthreads();

    // Perform bitonic sort in shared memory
    for (int size = 2; size <= blockDim.x; size = size * 2) {
        for (int stride = size / 2; stride > 0; stride = stride / 2) {
            int other_index = tid ^ stride;  // Find paired index using XOR

            if (other_index > tid) {  
                bool ascending = ((size & tid) == 0);  // Ascending or descending direction

                // Compare and swap based on direction
                bitonic_compare_and_swap(sm, tid, other_index, ascending);
            }
            __syncthreads();  // Synchronize threads after each stride
        }
    }

    // Write sorted chunk back to global memory
    if (curr_index < n) {
        arr[curr_index] = sm[tid];
    }
}
