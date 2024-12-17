# Analysis of Parallel Sorting Algorithms in PyCUDA

## Abstract

This project explores GPU-accelerated sorting algorithms using PyCUDA, focusing on Odd-Even Sort, Bitonic Sort, and advanced hybrid parallel merge techniques. By optimizing synchronization, memory access, and load balancing, a speedup of **22.22x** was achieved compared to a sequential CPU mergesort for a vector size of $2^{28}$.

Key Highlights:

* Objective: Achieve significant speedup over sequential mergesort by utilizing GPU acceleration.
* Baseline Implementation: A standard CPU-based mergesort was used as a reference point.
* GPU Optimizations:
  * Implemented Odd-Even Sort and Bitonic Sort.
  * Optimized with tiling, shared memory usage, and parallel merging techniques.
  * Reduced synchronization and memory access overhead.
* Results: Achieved a **22.22x** speedup over the sequential mergesort for datasets of size $2^{28}$.

This project demonstrates the scalability and efficiency of GPU-accelerated sorting algorithms for handling large-scale datasets.

---

## Key Results

- **Platform**: NVIDIA L4 GPU, Intel Cascade Lake CPU, Google Cloud Platform.
- **Baseline Sequential Sort**: Python's `numpy` mergesort.
- **Best Speedup**: 22.22x using a fully optimized **Flattened Tiled Parallel Merge**.


| Array Size | Sequential (s) | Odd-Even Naive Merge (s) | Bitonic Sort Entire (s) | Chunked Bitonic Chunked Merge (s) | Fully Optimized Merge (s) |
|------------|----------------|--------------------------|--------------------------|-----------------------------------|---------------------------|
| $2^{10}$   | 8.40e-5        | 8.87e-4                 | 2.45e-3                 | 6.73e-4                          | 6.83e-4                  |
| $2^{16}$   | 5.13e-3        | 5.86e-3                 | 5.21e-3                 | 1.21e-3                          | 1.22e-3                  |
| $2^{22}$   | 4.71e-1        | 3.05e-1                 | 2.58e-2                 | 1.92e-2                          | 1.56e-2                  |
| $2^{28}$   | 3.40e+1        | 2.01e+1                 | 3.90e+0                 | 2.18e+0                          | 1.53e+0                  |


---

## Key Algorithms and Optimizations

### 1. Odd-Even Sort

- **Description**: Alternates between comparing and swapping adjacent elements in odd and even phases until the array is sorted. Well-suited for parallelization due to independence of operations in each phase.
- **Key Characteristics**:
  - Sequential Time Complexity: $O(n^2)$
  - Parallel Time Complexity: $O(n)$
- **GPU Optimization**:
  - Each GPU thread independently compares and swaps elements.

### 2. Bitonic Sort

- **Description**: Sorts an array by dividing it into smaller bitonic sequences (ascending and descending), then merging these sequences until the array is fully sorted.
- **Key Characteristics**:
  - Sequential Time Complexity: $O(n \log (n)^2)$
  - Parallel Time Complexity: $O(\log (n)^2)$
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
  - Results in a ~22.22x speedup over the sequential baseline for large vector sizes.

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

## Installation

Download [CUDA Toolkit ](https://developer.nvidia.com/cuda-downloads?/)

Create python virtual environment.

```bash
python -m venv {venv_dir}
```

Activate new virtual environment.

```bash
source {venv_dir}/bin/activate
```

Install required packages within venv.

```
pip install -r requirements.txt
```

## Usage

Activate and run within venv.

```bash
source {venv_dir}/bin/activate
```

### Complete Flow

1. Run the driver
2. Correctly reference generated file in read_stats() in plot.py
3. Run the plotting file with the below command

```bash
python driver.py
# rename stats file (optional)
# edit file_name in read_stats() to reference generated stats file
python plot.py
```

### driver.py

Runs suite of tests from mergesort.py.

```bash
python driver.py
```

Returns overall and device runtimes outputed to stdout per implementation, averaged over a defined number of iterations.
Outputs the results to a stats file in the /stats folder, named with timestamp.

Specific test parameters can be editied within driver.py

```python
# array_powers is a list that defines our test case sizes
# vector sizes will be of the form 2 ** array_powers[i]
# vector sizes should only be powers of two
array_powers[n]

# all_modes is a list of implementations we have performed (described in further detail below in thei README)
all_modes = ["sequential", "odd_even_entire", ....]

# iters defines the number of iterations per implementation that will be run to collect stats
iters = 10

# verify_results defines whether the arrays will be tested for functional correctness
verify_results = False


```

### plot.py

Reads results from json file in stats directory and plots overall and device
times, saved in the plots directory. Data cleaning parameters can be editied
within read_stats function.

Use read_stats to read specified json file from the stats directory.

```python
df = read_stats("all_stats.json", include_modes=modes)
```

Run plotting functions on stats file.

```bash
python plot.py
```

## Miscellaneous

### timing.py

Provides a wrapper that allows easy timing via Python's built in time library. Additional cuda timings must be inserted within host functions in sorting.py to ensure device timings can be properly measured.

This file is taken entirely from the Heterogeneous Computing assignments from the class.

### bitonic_sort.cu

This is a cuda file that defines the kernels for bitonic sorting. Documentation for the kernels themselves can be found within the file.

### odd_even_sort.cu

This is a cuda file that defines the kernels for odd-even sorting. Documentation for the kernels themselves can be found within the file.

### merge.cu

This is a cuda file that defines the kernels for parallel merges. Documentation for the kernels themselves can be found within the file.

### /stats

A folder that contains stats from runs of driver.py. By default, it will contain the two runs that we used for our graphs, and generate the plots that are provided by default in the /plots folder.

### /plots

A folder that contains plots from our runs. Some of these are included in the report, and some are for reference. 
