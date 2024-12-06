# MergeSort

MergeSort is a PyCUDA library that sorts using parallel sort and merge algorithms.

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

Specific test parameters can be editied within driver.py
```python
# array_powers configures array_sizes with 2**n
array_powers[n]

# modes specifies which algorithm ('mode') to run from modes
modes['mode']
```