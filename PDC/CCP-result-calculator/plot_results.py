import matplotlib.pyplot as plt
import statistics
import csv

results = {}

with open("benchmark_results.csv", "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        name = row["Configuration"]
        times = [float(row[f"Run {i}"]) for i in range(1, 6)]

        results[name] = {
            "workers": int(row["Workers"]),
            "median": statistics.median(times)
        }

configurations = ["Serial", "Parallel-1", "Parallel-2",
                  "Parallel-4", "Parallel-8"]

labels = ["Serial", "1 Worker", "2 Workers",
          "4 Workers", "8 Workers"]

medians = [results[c]["median"] for c in configurations]

serial_median = medians[0]

speedups = [serial_median / t for t in medians]

worker_counts = [1, 2, 4, 8]

efficiencies = [
    speedups[i + 1] / worker_counts[i]
    for i in range(4)
]

# GRAPH 1: EXECUTION TIME - BAR CHART

plt.figure(figsize=(9, 6))

plt.bar(labels, medians)

plt.title("Execution Time Comparison")
plt.xlabel("Configuration")
plt.ylabel("Median Execution Time (seconds)")
plt.grid(axis="y")

plt.tight_layout()
plt.savefig("execution_time.png", dpi=300)
plt.close()


# GRAPH 2: SPEEDUP - HORIZONTAL BAR CHART

plt.figure(figsize=(9, 6))

plt.barh(
    ["1 Worker", "2 Workers", "4 Workers", "8 Workers"],
    speedups[1:]
)

plt.axvline(1.0, linestyle="--", label="Serial baseline (1.0)")
plt.axvline(2.0, linestyle=":", label="Target speedup (2.0)")

plt.title("Speedup Comparison by Worker Count")
plt.xlabel("Speedup")
plt.ylabel("Number of Worker Processes")

plt.legend()
plt.grid(axis="x")
plt.tight_layout()

plt.savefig("speedup.png", dpi=300)
plt.close()
# GRAPH 3: EFFICIENCY - LINE GRAPH WITH POINTS

plt.figure(figsize=(9, 6))

plt.plot(
    worker_counts,
    efficiencies,
    marker="o",
    markersize=8,
    linewidth=2
)

plt.title("Parallel Efficiency vs Number of Workers")
plt.xlabel("Number of Worker Processes")
plt.ylabel("Parallel Efficiency")

plt.xticks(worker_counts)
plt.grid(True)

plt.tight_layout()
plt.savefig("efficiency.png", dpi=300)
plt.close()


print("All three graphs generated successfully!")
print("1. execution_time.png - Bar Chart")
print("2. speedup.png - Point Graph")
print("3. efficiency.png - Line Graph")