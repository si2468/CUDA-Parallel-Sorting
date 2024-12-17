// function to get the input range that each thread needs to look at
// This function is taken from the textbook: Programming Massively Parallel Processors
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

// This function is taken from the textbook: Programming Massively Parallel Processors
// function to merge m elements from sorted array A with n elements from sorted array B into array C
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

// This function is taken from the textbook: Programming Massively Parallel Processors
// function to handle merging of two sorted arrays A and B with sizes m and n respectively into C (all in global memory)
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


// This function builds off of the previous function by performing the merge in chunks
// The purpose of this kernel is to merge pairs of sorted chunks of the input array 'arr' into 'C' in global memory
// The merging is done in parallel using multiple threads, with each thread handling a portion of the arrays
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

    // these are the relavant pointers - ranges in the blocked A subarray, ranges in the blocked B subarray, and the rank in the global C array
    int i_curr = blocked_i_curr;
    int i_next = blocked_i_next;
    int j_curr = blocked_j_curr;
    int j_next = blocked_j_next;
    int k_curr = A_chunk_start_index + blocked_k_curr;

    //sequentially merge however many elements each thread is set to merge

    merge_sequential(&A[i_curr], i_next - i_curr, &B[j_curr], j_next - j_curr, &C[k_curr]);

}

__global__ void tiled_merge_kernel(int* arr, int* C, int chunk_size, int tile_size, int arr_offset) {
    // A references first chunk of size chunk_size, B references second chunk of size chunk_size both stored consecutively in arr
    // C references the output array of size 2 * chunk_size
    // tile_size is the number of elements to merge in parallel
    // arr_offset is the absolute offset of the current chunk pair

    // shared memory filled with tile_size elements of A and B
    extern __shared__ int shm[];
    int* A_s = &shm[0];
    int* B_s = &shm[tile_size];
    // compute output indices for current block
    int c_block = (2 * chunk_size + gridDim.x - 1) / gridDim.x; // ceil(2 * chunk_size / gridDim.x)
    int C_curr = blockIdx.x * c_block;
    int C_next = min((blockIdx.x + 1) * c_block, 2 * chunk_size);

    // A and B are two consecutive chunks of size chunk_size
    // absolute offset for current chunk pair from arr_offset
    int* A = arr + arr_offset;
    int* B = arr + chunk_size + arr_offset;
    int* C_offset = C + arr_offset;

    // calculate block-level co-rank and share with other threads in block
    if (threadIdx.x == 0) {
        A_s[0] = co_rank(C_curr, A, chunk_size, B, chunk_size);
        A_s[1] = co_rank(C_next, A, chunk_size, B, chunk_size);
    }
    __syncthreads();

    // compute block-level co-rank for A and B
    int A_curr = A_s[0];
    int A_next = A_s[1];
    int B_curr = C_curr - A_curr;
    int B_next = C_next - A_next;
    __syncthreads();

    // compute block-level lengths for A,B,C
    int C_length = C_next - C_curr;
    int A_length = A_next - A_curr;
    int B_length = B_next - B_curr;
    // completed elements in A,B,C
    int C_completed = 0;
    int A_consumed = 0;
    int B_consumed = 0;
    // number of tiles processed
    int counter = 0;
    // number of tiles to process
    int total_iteration = (C_length + tile_size - 1) / tile_size; // ceil(C_length / tile_size)

    while (counter < total_iteration) {
        // load tile_size A elements into shared memory
        for(int i = 0; i < tile_size; i+=blockDim.x) {
            // stride by blockDim.x if blockDim.x < tile_size
            if (i + threadIdx.x < A_length - A_consumed) {
                A_s[i + threadIdx.x] = A[A_curr + A_consumed + i + threadIdx.x];
            }
        }
        // load tile_size B elements into shared memory
        for(int i = 0; i < tile_size; i+=blockDim.x) {
            if (i + threadIdx.x < B_length - B_consumed) {
                B_s[i + threadIdx.x] = B[B_curr + B_consumed + i + threadIdx.x];
            }
        }
        __syncthreads();

        // compute current and next tile indices
        int c_curr = threadIdx.x * tile_size / blockDim.x;
        int c_next = (threadIdx.x + 1) * tile_size / blockDim.x;
        c_curr = min(c_curr, C_length - C_completed);
        c_next = min(c_next, C_length - C_completed);

        // compute co-rank for A and B relative to shared memory
        int a_curr = co_rank(c_curr, A_s, min(tile_size, A_length - A_consumed), B_s, min(tile_size, B_length - B_consumed));
        int b_curr = c_curr - a_curr;
        int a_next = co_rank(c_next, A_s, min(tile_size, A_length - A_consumed), B_s, min(tile_size, B_length - B_consumed));
        int b_next = c_next - a_next;

        merge_sequential(A_s + a_curr, a_next - a_curr, B_s + b_curr, b_next - b_curr, C_offset + C_curr + C_completed + c_curr);
        
        // update counters
        counter++;
        C_completed += tile_size;
        A_consumed += co_rank(tile_size, A_s, tile_size, B_s, tile_size);
        B_consumed = C_completed - A_consumed;
        __syncthreads();
    }
}

__global__ void chunked_tiled_merge_kernel(int* arr, int* C, int chunk_size, int tile_size) {
    // A references first chunk of size chunk_size, B references second chunk of size chunk_size both stored consecutively in arr
    // C references the output array of size 2 * chunk_size
    // tile_size is the number of elements to merge in parallel

    // shared memory filled with tile_size elements of A and B
    extern __shared__ int shm[];
    int* A_s = &shm[0];
    int* B_s = &shm[tile_size];
    // compute output indices for current block
    int c_block = (2 * chunk_size + gridDim.x - 1) / gridDim.x; // ceil(2 * chunk_size / gridDim.x)
    int C_curr = blockIdx.x * c_block;
    int C_next = min((blockIdx.x + 1) * c_block, 2 * chunk_size);

    // A and B are two consecutive chunks of size chunk_size
    // absolute offset for current chunk pair calculated from blockIdx.y
    int arr_offset = blockIdx.y * 2 * chunk_size;
    int* A = arr + arr_offset;
    int* B = arr + arr_offset + chunk_size;
    int* C_offset = C + arr_offset;

    // calculate block-level co-rank and share with other threads in block
    if (threadIdx.x == 0) {
        A_s[0] = co_rank(C_curr, A, chunk_size, B, chunk_size);
        A_s[1] = co_rank(C_next, A, chunk_size, B, chunk_size);
    }
    __syncthreads();

    // compute block-level co-rank for A and B
    int A_curr = A_s[0];
    int A_next = A_s[1];
    int B_curr = C_curr - A_curr;
    int B_next = C_next - A_next;
    __syncthreads();

    // compute block-level lengths for A,B,C
    int C_length = C_next - C_curr;
    int A_length = A_next - A_curr;
    int B_length = B_next - B_curr;
    // completed elements in A,B,C
    int C_completed = 0;
    int A_consumed = 0;
    int B_consumed = 0;
    // number of tiles processed
    int counter = 0;
    // number of tiles to process
    int total_iteration = (C_length + tile_size - 1) / tile_size; // ceil(C_length / tile_size)

    while (counter < total_iteration) {
        // load tile_size A elements into shared memory
        for(int i = 0; i < tile_size; i+=blockDim.x) {
            // stride by blockDim.x if blockDim.x < tile_size
            if (i + threadIdx.x < A_length - A_consumed) {
                A_s[i + threadIdx.x] = A[A_curr + A_consumed + i + threadIdx.x];
            }
        }
        // load tile_size B elements into shared memory
        for(int i = 0; i < tile_size; i+=blockDim.x) {
            if (i + threadIdx.x < B_length - B_consumed) {
                B_s[i + threadIdx.x] = B[B_curr + B_consumed + i + threadIdx.x];
            }
        }
        __syncthreads();

        // compute current and next tile indices
        int c_curr = threadIdx.x * tile_size / blockDim.x;
        int c_next = (threadIdx.x + 1) * tile_size / blockDim.x;
        c_curr = min(c_curr, C_length - C_completed);
        c_next = min(c_next, C_length - C_completed);

        // compute co-rank for A and B relative to shared memory
        int a_curr = co_rank(c_curr, A_s, min(tile_size, A_length - A_consumed), B_s, min(tile_size, B_length - B_consumed));
        int b_curr = c_curr - a_curr;
        int a_next = co_rank(c_next, A_s, min(tile_size, A_length - A_consumed), B_s, min(tile_size, B_length - B_consumed));
        int b_next = c_next - a_next;

        merge_sequential(A_s + a_curr, a_next - a_curr, B_s + b_curr, b_next - b_curr, C_offset + C_curr + C_completed + c_curr);
        
        // update counters
        counter++;
        C_completed += tile_size;
        A_consumed += co_rank(tile_size, A_s, tile_size, B_s, tile_size);
        B_consumed = C_completed - A_consumed;
        __syncthreads();
    }
}

__global__ void flattened_chunked_tiled_merge_kernel(int* arr, int* C, int chunk_size, int tile_size, int blocks_per_pair) {
    // A references first chunk of size chunk_size, B references second chunk of size chunk_size both stored consecutively in arr
    // C references the output array of size 2 * chunk_size
    // tile_size is the number of elements to merge in parallel

    // compute block index from flattened grid
    int block_within_pair = blockIdx.x % blocks_per_pair;

    // shared memory filled with tile_size elements of A and B
    extern __shared__ int shm[];
    int* A_s = &shm[0];
    int* B_s = &shm[tile_size];
    // compute output indices for current block
    int c_block = (2 * chunk_size + blocks_per_pair - 1) / blocks_per_pair; // ceil(2 * chunk_size / blocks_per_pair)
    int C_curr = block_within_pair * c_block;
    int C_next = min(C_curr + c_block, 2 * chunk_size);

    // Determine the pair being merged
    int pair_idx = blockIdx.x / blocks_per_pair;
    int arr_offset = 2 * chunk_size * pair_idx;

    // A and B are two consecutive chunks of size chunk_size
    // offset for current chunk pair computed from flattened grid
    int* A = arr + arr_offset;
    int* B = arr + arr_offset + chunk_size;
    int* C_offset = C + arr_offset;

    // calculate block-level co-rank and share with other threads in block
    if (threadIdx.x == 0) {
        A_s[0] = co_rank(C_curr, A, chunk_size, B, chunk_size);
        A_s[1] = co_rank(C_next, A, chunk_size, B, chunk_size);
    }
    __syncthreads();

    // compute block-level co-rank for A and B
    int A_curr = A_s[0];
    int A_next = A_s[1];
    int B_curr = C_curr - A_curr;
    int B_next = C_next - A_next;
    __syncthreads();

    // compute block-level lengths for A,B,C
    int C_length = C_next - C_curr;
    int A_length = A_next - A_curr;
    int B_length = B_next - B_curr;
    // completed elements in A,B,C
    int C_completed = 0;
    int A_consumed = 0;
    int B_consumed = 0;
    // number of tiles processed
    int counter = 0;
    // number of tiles to process
    int total_iteration = (C_length + tile_size - 1) / tile_size; // ceil(C_length / tile_size)

    while (counter < total_iteration) {
        // load tile_size A elements into shared memory
        for(int i = 0; i < tile_size; i+=blockDim.x) {
            // stride by blockDim.x if blockDim.x < tile_size
            if (i + threadIdx.x < A_length - A_consumed) {
                A_s[i + threadIdx.x] = A[A_curr + A_consumed + i + threadIdx.x];
            }
        }
        // load tile_size B elements into shared memory
        for(int i = 0; i < tile_size; i+=blockDim.x) {
            if (i + threadIdx.x < B_length - B_consumed) {
                B_s[i + threadIdx.x] = B[B_curr + B_consumed + i + threadIdx.x];
            }
        }
        __syncthreads();

        // compute current and next tile indices
        int c_curr = threadIdx.x * tile_size / blockDim.x;
        int c_next = (threadIdx.x + 1) * tile_size / blockDim.x;
        c_curr = (c_curr <= C_length - C_completed) ? c_curr : C_length - C_completed;
        c_next = (c_next <= C_length - C_completed) ? c_next : C_length - C_completed;

        // compute co-rank for A and B relative to shared memory
        int a_curr = co_rank(c_curr, A_s, min(tile_size, A_length - A_consumed), B_s, min(tile_size, B_length - B_consumed));
        int b_curr = c_curr - a_curr;
        int a_next = co_rank(c_next, A_s, min(tile_size, A_length - A_consumed), B_s, min(tile_size, B_length - B_consumed));
        int b_next = c_next - a_next;

        merge_sequential(A_s + a_curr, a_next - a_curr, B_s + b_curr, b_next - b_curr, C_offset + C_curr + C_completed + c_curr);
        
        // update counters
        counter++;
        C_completed += tile_size;
        A_consumed += co_rank(tile_size, A_s, min(tile_size, A_length - A_consumed), B_s, min(tile_size, B_length - B_consumed));
        B_consumed = C_completed - A_consumed;
        __syncthreads();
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