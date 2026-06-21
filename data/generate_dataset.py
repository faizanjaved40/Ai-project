"""Generate synthetic student academic dataset for the ML project."""

import numpy as np
import pandas as pd
from pathlib import Path


def percentage_to_grade(pct: float) -> str:
    if pct >= 90:
        return "A"
    if pct >= 80:
        return "B+"
    if pct >= 70:
        return "B"
    if pct >= 60:
        return "C"
    if pct >= 50:
        return "D"
    return "F"


def generate_student_data(n_records: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    attendance = rng.uniform(50, 100, n_records)
    previous_gpa = rng.uniform(1.5, 4.0, n_records)
    quiz_marks = rng.uniform(40, 100, n_records)
    assignment_marks = rng.uniform(40, 100, n_records)

    final_percentage = (
        0.15 * attendance
        + 0.25 * (previous_gpa / 4.0 * 100)
        + 0.30 * quiz_marks
        + 0.30 * assignment_marks
        + rng.normal(0, 3, n_records)
    )
    final_percentage = np.clip(final_percentage, 0, 100).round(1)
    final_gpa = np.clip(final_percentage / 100 * 4.0, 0, 4.0).round(2)

    grades = [percentage_to_grade(p) for p in final_percentage]
    pass_fail = ["Pass" if p >= 50 else "Fail" for p in final_percentage]

    return pd.DataFrame(
        {
            "Student_ID": [f"S{i:04d}" for i in range(1, n_records + 1)],
            "Attendance": attendance.round(1),
            "Previous_GPA": previous_gpa.round(2),
            "Quiz_Marks": quiz_marks.round(1),
            "Assignment_Marks": assignment_marks.round(1),
            "Final_GPA": final_gpa,
            "Final_Percentage": final_percentage,
            "Grade": grades,
            "Pass_Fail": pass_fail,
        }
    )


if __name__ == "__main__":
    output = Path(__file__).resolve().parent.parent / "student_data.csv"
    df = generate_student_data()
    df.to_csv(output, index=False)
    print(f"Generated {len(df)} records -> {output}")
