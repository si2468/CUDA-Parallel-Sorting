__global__ void odd_even_sort_entire(int32_t* arr, int n, int parity) {
    /**
     * Perform one phase of the odd-even sort on the entire array.
     *
     * Parameters:
     * - arr: Pointer to the array to be sorted (in global memory).
     * - n: Total size of the array.
     * - parity: Determines whether this is the "odd" or "even" phase of sorting.
     *
     * Description:
     * - Each thread handles a pair of adjacent elements based on the phase (odd or even).
     * - If the current index matches the parity and the element at `idx` is greater than its neighbor,
     *   the elements are swapped.
     */

    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // Global thread index
    if (idx < n - 1 && idx % 2 == parity % 2) {
        // Perform compare-and-swap if the elements are out of order
        if (arr[idx] > arr[idx + 1]) {
            int tmp = arr[idx];
            arr[idx] = arr[idx + 1];
            arr[idx + 1] = tmp;
        }
    }
}

__global__ void chunked_odd_even_sort(int32_t* a, int n) {
    /**
     * Perform an odd-even sort on individual chunks of the array.
     *
     * Parameters:
     * - a: Pointer to the array to be sorted (in global memory).
     * - n: Total size of the array.
     *
     * Description:
     * - Each block is responsible for sorting a chunk of the array.
     * - The array is divided into chunks of size `blockDim.x`, one per block.
     * - Within each chunk, threads perform odd and even phases of sorting iteratively
     *   until the chunk is fully sorted.
     * - Shared memory is used to maintain a "done" flag that indicates whether the chunk
     *   is sorted.
     */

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
        __syncthreads();  // all threads should know about the done variable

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
    /**
     * Perform an odd-even sort on individual chunks using shared memory for optimization.
     *
     * Parameters:
     * - a: Pointer to the array to be sorted (in global memory).
     * - n: Total size of the array.
     *
     * Description:
     * - Each block is responsible for sorting a chunk of the array.
     * - Chunks are loaded into shared memory to minimize global memory access.
     * - Within each chunk, threads perform odd and even phases of sorting iteratively
     *   until the chunk is fully sorted.
     * - The sorted chunk is written back to global memory at the end.
     */

    int tid = threadIdx.x;  // Thread index within block
    int blockStart = blockIdx.x * blockDim.x;  // Start index of the chunk for this block
    int blockSize = blockDim.x;  // Number of elements in the chunk
    int globalIndex = blockStart + tid;  // Global index of the thread

    // Ensure we don't access beyond the array bounds
    if (globalIndex >= n) return;

    // Allocate shared memory for the chunk
    extern __shared__ int sm[];

    // Load chunk into shared memory if within bounds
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
        __syncthreads();  // all threads should know about the done variable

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

    // Write sorted chunk back to global memory
    if (globalIndex < n) {
        a[globalIndex] = sm[tid];
    }
}
