
import subprocess
import psutil
import time
import sys

COMMAND = [sys.executable, "parallel.py", "8"]

print("Starting memory measurement...")
print("Configuration: 8 worker processes")

process = subprocess.Popen(
    COMMAND,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True
)

main_process = psutil.Process(process.pid)

peak_memory = 0

while process.poll() is None:
    try:
        processes = [main_process] + main_process.children(recursive=True)

        total_memory = 0

        for p in processes:
            try:
                total_memory += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        if total_memory > peak_memory:
            peak_memory = total_memory

    except psutil.NoSuchProcess:
        pass

    time.sleep(0.05)

output, _ = process.communicate()

print("\n========== PARALLEL PROGRAM OUTPUT ==========")
print(output)

peak_mb = peak_memory / (1024 * 1024)
peak_gb = peak_memory / (1024 * 1024 * 1024)

print("========== MEMORY MEASUREMENT ==========")
print(f"Peak aggregate memory: {peak_mb:.2f} MB")
print(f"Peak aggregate memory: {peak_gb:.4f} GB")

if peak_gb <= 1:
    print("Memory requirement: PASSED (within 1 GB)")
else:
    print("Memory requirement: EXCEEDED (above 1 GB)")
