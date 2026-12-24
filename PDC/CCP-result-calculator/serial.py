
import csv
import time
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP


# Grade definitions
GRADE_TABLE = [
    (85, "A", 400),
    (80, "A-", 367),
    (75, "B+", 333),
    (70, "B", 300),
    (65, "B-", 267),
    (60, "C+", 233),
    (55, "C", 200),
    (50, "C-", 167),
    (0, "F", 0)
]

GRADE_ORDER = [
    "A", "A-", "B+", "B", "B-",
    "C+", "C", "C-", "F"
]


def calculate_grade(marks):
    for minimum, grade, points in GRADE_TABLE:
        if marks >= minimum:
            return grade, points

    raise ValueError("Invalid marks")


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


def process_results(records):

    students = {}
    distribution = {
        f"C{i:02d}": {grade: 0 for grade in GRADE_ORDER}
        for i in range(1, 41)
    }

    # Process every examination record
    for student_id, class_id, course, credits, marks in records:

        grade, points = calculate_grade(marks)

        if student_id not in students:
            students[student_id] = {
                "class_id": class_id,
                "weighted_points": 0,
                "total_credits": 0
            }

        students[student_id]["weighted_points"] += points * credits
        students[student_id]["total_credits"] += credits

        distribution[course][grade] += 1

    # Calculate GPA using integer hundredths and half-up rounding
    gpas = {}

    for student_id, data in students.items():

        numerator = data["weighted_points"]
        denominator = data["total_credits"]

        gpa_hundredths = (
            numerator * 2 + denominator
        ) // (2 * denominator)

        gpas[student_id] = gpa_hundredths / 100

    # Group students by class
    classes = defaultdict(list)

    for student_id, data in students.items():
        classes[data["class_id"]].append(student_id)

    # Calculate competition ranks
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

    # GPA output
    with open("gpa.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["student_id", "gpa"])

        for student_id in sorted(gpas):
            writer.writerow([
                student_id,
                f"{gpas[student_id]:.2f}"
            ])

    # Ranking output
    with open("ranks.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "student_id", "gpa", "rank"])

        ordered = sorted(
            students,
            key=lambda sid: (
                students[sid]["class_id"],
                ranks[sid],
                sid
            )
        )

        for student_id in ordered:
            writer.writerow([
                students[student_id]["class_id"],
                student_id,
                f"{gpas[student_id]:.2f}",
                ranks[student_id]
            ])

    # Distribution output
    with open("distribution.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["course_code", "grade", "count"])

        for course in sorted(distribution):
            for grade in GRADE_ORDER:
                writer.writerow([
                    course,
                    grade,
                    distribution[course][grade]
                ])


if __name__ == "__main__":

    print("Loading input.csv...")

    records = load_input()

    print(f"Loaded {len(records):,} records.")

    # Timer starts after input is completely loaded
    start = time.perf_counter()

    gpas, ranks, distribution, students = process_results(records)

    # Timer stops before writing output files
    end = time.perf_counter()

    processing_time = end - start

    write_outputs(gpas, ranks, distribution, students)

    print("\nSERIAL PROCESSING COMPLETED")
    print(f"Students processed: {len(students):,}")
    print(f"Records processed: {len(records):,}")
    print(f"Processing time: {processing_time:.4f} seconds")
    print("Output files generated:")
    print("gpa.csv")
    print("ranks.csv")
    print("distribution.csv")
