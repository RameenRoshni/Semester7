
import csv
import sys
import time
import multiprocessing as mp
from collections import defaultdict

GRADE_TABLE = [
    (85, 0, 400),
    (80, 1, 367),
    (75, 2, 333),
    (70, 3, 300),
    (65, 4, 267),
    (60, 5, 233),
    (55, 6, 200),
    (50, 7, 167),
    (0, 8, 0)
]

GRADE_ORDER = ["A", "A-", "B+", "B", "B-", "C+", "C", "C-", "F"]
CHUNK_SIZE = 10000


def load_input():
    records = []

    with open("input.csv", "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            records.append((
                int(row["student_id"]),
                int(row["class_id"]),
                row["course_code"],
                int(row["credit_hours"]),
                int(row["marks"])
            ))

    return records


def process_chunk(records_chunk):
    """Process one chunk and return its partial results."""

    student_totals = {}
    distribution = [[0] * 9 for _ in range(40)]

    for student_id, class_id, course, credits, marks in records_chunk:

        # Find the grade and grade points.
        for minimum, grade_index, points in GRADE_TABLE:
            if marks >= minimum:
                break

        # Convert course code, for example C01, to index 0.
        course_index = int(course[1:]) - 1
        distribution[course_index][grade_index] += 1

        # Calculate partial student totals.
        if student_id not in student_totals:
            student_totals[student_id] = [class_id, 0, 0]

        student_totals[student_id][1] += points * credits
        student_totals[student_id][2] += credits

    return student_totals, distribution


def divide_into_chunks(records):
    """Yield small portions of the input records."""

    for start in range(0, len(records), CHUNK_SIZE):
        yield records[start:start + CHUNK_SIZE]


def calculate_final_results(records, workers):
    """Run chunks in parallel and combine worker results."""

    students = {}
    distribution = [[0] * 9 for _ in range(40)]

    with mp.Pool(processes=workers) as pool:

        results = pool.imap_unordered(
            process_chunk,
            divide_into_chunks(records),
            chunksize=1
        )

        for partial_students, partial_distribution in results:

            # Combine student totals from each worker.
            for student_id, values in partial_students.items():

                if student_id not in students:
                    students[student_id] = values.copy()

                else:
                    students[student_id][1] += values[1]
                    students[student_id][2] += values[2]

            # Combine the workers' local grade counters.
            for course_index in range(40):
                for grade_index in range(9):
                    distribution[course_index][grade_index] += (
                        partial_distribution[course_index][grade_index]
                    )

    # Calculate final GPA using integer arithmetic.
    gpas = {}

    for student_id, values in students.items():
        weighted_points = values[1]
        total_credits = values[2]

        gpa_hundredths = (
            weighted_points * 2 + total_credits
        ) // (2 * total_credits)

        gpas[student_id] = gpa_hundredths

    # Group students by class.
    classes = defaultdict(list)

    for student_id, values in students.items():
        class_id = values[0]
        classes[class_id].append(student_id)

    # Assign competition ranks within each class.
    ranks = {}

    for class_id, student_ids in classes.items():

        sorted_students = sorted(
            student_ids,
            key=lambda sid: (-gpas[sid], sid)
        )

        previous_gpa = None
        current_rank = 0

        for position, student_id in enumerate(sorted_students, start=1):

            current_gpa = gpas[student_id]

            if current_gpa != previous_gpa:
                current_rank = position

            ranks[student_id] = current_rank
            previous_gpa = current_gpa

    return gpas, ranks, distribution, students


def write_outputs(gpas, ranks, distribution, students):

    with open("parallel_gpa.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["student_id", "gpa"])

        for student_id in sorted(gpas):
            writer.writerow([
                student_id,
                f"{gpas[student_id] / 100:.2f}"
            ])

    with open("parallel_ranks.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "student_id", "gpa", "rank"])

        ordered = sorted(
            students,
            key=lambda sid: (
                students[sid][0],
                ranks[sid],
                sid
            )
        )

        for student_id in ordered:
            writer.writerow([
                students[student_id][0],
                student_id,
                f"{gpas[student_id] / 100:.2f}",
                ranks[student_id]
            ])

    with open("parallel_distribution.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["course_code", "grade", "count"])

        for course_index in range(40):
            course = f"C{course_index + 1:02d}"

            for grade_index, grade in enumerate(GRADE_ORDER):
                writer.writerow([
                    course,
                    grade,
                    distribution[course_index][grade_index]
                ])


if __name__ == "__main__":

    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4

    if workers not in [1, 2, 4, 8]:
        raise ValueError("Worker count must be 1, 2, 4, or 8.")

    print("Loading input.csv...")
    records = load_input()
    print(f"Loaded {len(records):,} records.")

    # Timer includes process creation, parallel work and aggregation.
    start = time.perf_counter()

    gpas, ranks, distribution, students = calculate_final_results(
        records, workers
    )

    end = time.perf_counter()
    processing_time = end - start

    # Output writing is outside the timed processing phase.
    write_outputs(gpas, ranks, distribution, students)

    print("\nPARALLEL PROCESSING COMPLETED")
    print(f"Worker processes: {workers}")
    print(f"Students processed: {len(students):,}")
    print(f"Records processed: {len(records):,}")
    print(f"Processing time: {processing_time:.4f} seconds")

    print("\nOutput files generated:")
    print("parallel_gpa.csv")
    print("parallel_ranks.csv")
    print("parallel_distribution.csv")
