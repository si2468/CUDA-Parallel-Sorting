# Parallel Sort

A PyCUDA library that sorts using parallel sort and merge algorithms.

## Installation
Download [CUDA Toolkit ](https://developer.nvidia.com/cuda-downloads?/) 

Create python virtual environment.
```bash
python -m venv {venv_dir}
```

Install required packages.
```
pip install -r requirements.txt
```

## Usage

Activate and run within venv.
```bash
source {venv_dir}/bin/activate
```

### driver.py

Runs suite of tests from mergesort.py.

```bash
python driver.py
```

Returns overall and device runtimes outputed to stdout per sorting algorithm. 
Additionally saves output as a json to the stats directory. Specific test 
parameters can be editied within driver.py.
```python
# array_powers configures array_sizes with 2**n
array_powers[n]

# modes specifies which algorithm ('mode') to run from modes
modes['mode']
```

### plot.py

Reads results from json file in stats directory and plots overall and device 
times, saved in the plots directory. Data cleaning parameters can be editied 
within read_stats function.

```bash
python plot.py
```


# Analysis of Parallel Sorting Algorithms in PyCUDA

## Abstract
This project explores GPU-accelerated sorting algorithms using PyCUDA, focusing on Odd-Even Sort, Bitonic Sort, and advanced hybrid parallel merge techniques. By optimizing synchronization, memory access, and load balancing, a speedup of **9.87x** was achieved compared to a sequential CPU mergesort for a vector size of \(2^{28}\).

---

## Key Results

- **Platform**: NVIDIA L4 GPU, Intel Cascade Lake CPU, Google Cloud Platform.
- **Baseline Sequential Sort**: Python's `numpy` mergesort.
- **Best Speedup**: 9.87x using a fully optimized **Flattened Tiled Parallel Merge**.

| Array Size | Sequential (s) | Bitonic Sort Entire (s) | Fully Optimized Merge (s) | Speedup |
|------------|----------------|-------------------------|---------------------------|---------|
| \(2^{10}\) | 8.8e-5         | 2.4e-3                 | 6.9e-4                   | 12.7x   |
| \(2^{16}\) | 4.3e-3         | 5.0e-3                 | 1.2e-3                   | 3.6x    |
| \(2^{22}\) | 3.1e-1         | 2.5e-2                 | 2.2e-2                   | 14.1x   |
| \(2^{28}\) | 22.7           | 3.5                    | 2.3                      | 9.87x   |

---

## Key Algorithms and Optimizations

### 1. Odd-Even Sort
- **Description**: Alternates between comparing and swapping adjacent elements in odd and even phases until the array is sorted. Well-suited for parallelization due to independence of operations in each phase.
- **Key Characteristics**:
  - Sequential Time Complexity: \(O(n^2)\)
  - Parallel Time Complexity: \(O(n)\)
- **GPU Optimization**:
  - Each GPU thread independently compares and swaps elements.

### 2. Bitonic Sort
- **Description**: Sorts an array by dividing it into smaller bitonic sequences (ascending and descending), then merging these sequences until the array is fully sorted.
- **Key Characteristics**:
  - Sequential Time Complexity: \(O(n \log^2 n)\)
  - Parallel Time Complexity: \(O(\log^2 n)\)
  - Regular data access patterns make it highly parallelizable.
- **GPU Optimization**:
  - Divides data into bitonic sequences, processed by threads in parallel.

### 3. Parallel Merge
- **Description**: Merges multiple sorted chunks into a single sorted array by leveraging the **co-rank** function. 
  - **Co-Rank Function**: Calculates the range of elements from two sorted arrays (`A` and `B`) that should fill a specific segment of the output array `C`.
  - This function uses a binary search mechanism for efficient computation.
- **Key Characteristics**:
  - Recursive merge starting from sorted subarrays until entire array merged.
- **GPU Optimization**:
  - Parallelize individual merge operations for each sorted chunk within a merge phase to reduce synchronization overhead.

### 4. Hybrid Optimization: Flattened Tiled Parallel Merge
- **Description**: Performs **Bitonic Sort** to sort subarrays, then uses a tiled **Parallel Merge** to merge subarrays efficiently.
- **Key Features**:
  - Preprocess subarrays with **Bitonic Sort** then pair subarrays for merges.
  - Divides sorted subarrays into tiles, which are loaded into shared memory.
  - Each tile is processed independently to generate the merged output.
- **GPU Optimization**:
  - Utilizes maximum available shared memory for larger tile sizes, up to 6144 integers (device limit).
  - Flattened grid indexing removes the constraints of CUDA's grid.y limit, enabling scalability to larger datasets.
  - Results in a ~9.87x speedup over the sequential baseline for large vector sizes.

---

## Tools and Techniques
- **Software**: PyCUDA, CUDA, Python.
- **Optimizations**:
  - Shared memory for reduced global memory accesses.
  - Tiling strategies for better memory coalescing.
  - Flattened indexing to overcome CUDA grid limitations.

---

## Conclusion
The project successfully demonstrated that GPU-accelerated sorting algorithms can significantly outperform sequential implementations for large datasets. Future work could include:
- Exploring hybrid CPU-GPU approaches.
- Improving memory efficiency using advanced tiling techniques.
- Investigating other sorting algorithms for improved scalability.
