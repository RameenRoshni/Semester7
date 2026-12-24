import csv
import random
# Assignment parameters
REG_ID = 235123
N = 1_800_000
COURSES = range(1, 41)
def generate_input():
    rng = random.Random(REG_ID)
    records = []
    students = N // 5
    for student_id in range(1, students + 1):
        # Random class between 1 and 20
        class_id = rng.randint(1, 20)
        # Select 5 different courses
        selected_courses = rng.sample(COURSES, 5)
        for course_number in selected_courses:
            course_code = f"C{course_number:02d}"
            # Credit hours = (k mod 4) + 1
            credit_hours = (course_number % 4) + 1
            # Random marks between 0 and 100
            marks = rng.randint(0, 100)
            records.append((
                student_id,
                class_id,
                course_code,
                credit_hours,
                marks
            ))
    # Shuffle all examination records
    rng.shuffle(records)
    # Write input CSV
    with open("input.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "student_id",
            "class_id",
            "course_code",
            "credit_hours",
            "marks"
        ])
        writer.writerows(records)
    print("Input file generated successfully!")
    print(f"Registration ID seed: {REG_ID}")
    print(f"Total students: {students}")
    print(f"Total records: {len(records)}")
if __name__ == "__main__":
    generate_input()
