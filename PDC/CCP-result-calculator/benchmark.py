
import csv
import time
import statistics

from serial import load_input, process_results
from parallel import calculate_final_results

TRIALS = 5
WORKER_COUNTS = [1, 2, 4, 8]


def main():
    print("Loading input.csv...")
    records = load_input()
    print(f"Loaded {len(records):,} records.")

    results = []

    # Serial benchmark
    print("\n========== SERIAL BENCHMARK ==========")
    serial_times = []

    for run in range(1, TRIALS + 1):
        start = time.perf_counter()
        process_results(records)
        elapsed = time.perf_counter() - start

        serial_times.append(elapsed)
        print(f"Run {run}: {elapsed:.4f} seconds")

    serial_average = statistics.mean(serial_times)
    print(f"Average Serial Time: {serial_average:.4f} seconds")

    results.append(["Serial", 0, *serial_times, serial_average])

    # Parallel benchmark
    for workers in WORKER_COUNTS:
        print(f"\n========== PARALLEL: {workers} WORKERS ==========")

        times = []

        for run in range(1, TRIALS + 1):
            start = time.perf_counter()
            calculate_final_results(records, workers)
            elapsed = time.perf_counter() - start

            times.append(elapsed)
            print(f"Run {run}: {elapsed:.4f} seconds")

        average = statistics.mean(times)
        speedup = serial_average / average
        efficiency = speedup / workers

        print(f"Average Time: {average:.4f} seconds")
        print(f"Speedup: {speedup:.4f}")
        print(f"Efficiency: {efficiency:.4f}")

        results.append([f"Parallel-{workers}", workers,
                        *times, average])

    # Save all measurements
    with open("benchmark_results.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Configuration", "Workers",
            "Run 1", "Run 2", "Run 3", "Run 4", "Run 5",
            "Average"
        ])

        writer.writerows(results)

    # Final comparison table
    print("\n\n========== FINAL BENCHMARK COMPARISON ==========")
    print(f"{'Configuration':<18}{'Workers':<10}"
          f"{'Average Time (s)':<18}")

    for row in results:
        print(f"{row[0]:<18}{row[1]:<10}{row[-1]:<18.4f}")

    print("\nAll measurements saved in benchmark_results.csv")


if __name__ == "__main__":
    main()
