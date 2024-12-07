from pycuda import driver, compiler, gpuarray, tools
import pycuda.autoinit
class OddEvenSorter:
    def __init__(self):
        """
        Initialize module for Odd Even Sorting kernels.
        """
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
        """
        return compiler.SourceModule(kernel)