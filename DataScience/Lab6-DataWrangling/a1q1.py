import pandas as pd
data = {
    "Name": ["Rameen Roshni", "Sana", "Bilal", "Hira", "Usman", "Ali"],
    "Section": ["A", "A", "B", "B", "A", "B"],
    "City": ["Attock", "Kamra", "Attock", "Rawalpindi", "Kamra", "Islamabad"],
    "Marks": [85, 91, 55, 94, 65, 72],
}
dfOrbit = pd.DataFrame(data)
# (i) Students with marks > 70
high_scorers = dfOrbit[dfOrbit["Marks"] > 70]
print("--- Marks > 70 ---")
print(high_scorers)
# (ii) Average marks by section
avg_section = dfOrbit.groupby("Section")["Marks"].mean()
print("\n--- Average Marks by Section ---")
print(avg_section)
# (iii) Add Grade column
def assign_grade(m):
    if m >= 80:
        return "A"
    elif m >= 60:
        return "B"
    else:
        return "C"
dfOrbit["Grade"] = dfOrbit["Marks"].apply(assign_grade)
# (iv) Sort by marks descending
dfOrbit = dfOrbit.sort_values(by="Marks", ascending=False)
print("\n--- Sorted DataFrame (dfOrbit) ---")
print(dfOrbit)
