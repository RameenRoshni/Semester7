# Parallel Examination Result Processing System

## 1. Project Overview

This project implements a university examination result processing system using Python. It compares serial processing with parallel processing using Python's multiprocessing module.

The system processes examination records and generates:

- Student GPA calculations
- Class-wise competition rankings
- Course-wise grade distributions
- Performance benchmark results
- Memory usage measurements

## 2. Technologies Used

- Python 3.14
- multiprocessing
- CSV
- psutil
- Matplotlib
- Ubuntu on WSL 2

## 3. Hardware and Software Environment

- Processor: AMD Ryzen 5 7430U with Radeon Graphics
- CPU cores: 6
- Logical processors: 12
- Operating system: Ubuntu on WSL 2
- Python version: 3.14.4

## 4. Dataset Information

- Registration number used as random seed: 235123
- Total examination records: 1,800,000
- Total students: 360,000
- Records per student: 5
- Classes: 20
- Available courses: 40

The dataset is generated using `generator.py`. The generated `input.csv` file is not included in this repository.

## 5. Project Files

| File | Description |
| generator.py | Generates the examination dataset |
| serial.py | Performs serial result processing |
| parallel.py | Performs parallel processing using multiprocessing.Pool |
| benchmark.py | Measures serial and parallel execution times |
| memory_test.py | Measures aggregate memory usage |
| plot_results.py | Generates performance graphs |
| README.md | Project documentation |
| requirements.txt | Required Python packages |

## 6. Installation

Clone the repository:

```bash
git clone https://github.com/RameenRoshni/PDC-CCP.git
cd PDC-CCP
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 7. Execution Instructions

### Step 1: Generate Dataset

```bash
python generator.py
```

This generates the `input.csv` dataset.

### Step 2: Run Serial Processing

```bash
python serial.py
```

### Step 3: Run Parallel Processing

Run the program with different worker counts:

```bash
python parallel.py 1
python parallel.py 2
python parallel.py 4
python parallel.py 8
```

### Step 4: Run Performance Benchmark

```bash
python benchmark.py
```

The benchmark performs five experimental runs for each configuration and saves the results in `benchmark_results.csv`.

### Step 5: Measure Memory Usage

```bash
python memory_test.py
```

### Step 6: Generate Performance Graphs

```bash
python plot_results.py
```

## 8. Experimental Results

The following are the median execution times obtained using the final dataset.

| Configuration | Median Time (seconds) | Speedup | Efficiency |
| Serial | 3.0265 | 1.0000 | - |
| Parallel - 1 Worker | 3.7765 | 0.8014 | 0.8014 |
| Parallel - 2 Workers | 3.8767 | 0.7807 | 0.3903 |
| Parallel - 4 Workers | 3.7932 | 0.7979 | 0.1995 |
| Parallel - 8 Workers | 3.8023 | 0.7960 | 0.0995 |

### Memory Measurement

- Worker processes: 8
- Peak aggregate memory: 619.55 MB
- Maximum allowed memory: 1 GB
- Memory requirement: Passed

### Performance Observation

The serial implementation performed faster than the tested parallel configurations. Multiprocessing overhead, data transfer, and result aggregation increased the overall execution time.

The required speedup target of 2.0 with four workers was not achieved.

## 9. Output Files

The repository includes the generated results and experiment evidence:

- `gpa.csv`
- `ranks.csv`
- `distribution.csv`
- `parallel_gpa.csv`
- `parallel_ranks.csv`
- `parallel_distribution.csv`
- `benchmark_results.csv`
- `profiling.txt`
- `execution_time.png`
- `speedup.png`
- `efficiency.png`

## 10. Correctness Verification

Serial and parallel output files were compared using the Linux `diff` command.

```bash
diff gpa.csv parallel_gpa.csv
diff ranks.csv parallel_ranks.csv
diff distribution.csv parallel_distribution.csv
```

No differences in the output indicate that the corresponding serial and parallel files match.

## 11. Notes

- The generated input dataset is excluded from this repository.
- Run `generator.py` to recreate `input.csv`.
- Install the required packages using `requirements.txt` before executing the programs.