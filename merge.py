from pycuda import driver, compiler, gpuarray, tools
import pycuda.autoinit

class Merger:
    def __init__(self):
        """
        Initialize kernels for Merge.
        """
        self.mod = self.load_module()

    def load_module(self):
        kernel = """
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
                if (tid < A_size){
                    A_shared[tid] = A[tid];
                }
                if (tid < B_size){
                    B_shared[tid] = B[tid];
                }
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