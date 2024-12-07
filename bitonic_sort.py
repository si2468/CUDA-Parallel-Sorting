from pycuda import driver, compiler, gpuarray, tools
import pycuda.autoinit

class BitonicSorter:
    def __init__(self):
        """
        Initialize module for Bitonic Sorting kernels.
        """
        self.mod = self.load_module()
    def load_module(self):
        kernel = """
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
        """
        return compiler.SourceModule(kernel)