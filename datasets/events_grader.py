from .graders import *
from .events_grader import *
from numpy.random import uniform

def events_grader(row):
    def eventCountGrade():
        grade = int(row["event_count"] > 50) + int(row["event_count"] > 100) + int(row["event_count"] > 180)
        return (grade / 3)

    def bigEventsGrade():
        big = row["concert"] + row["festival"] + row["party"] + row["theater"]
        grade = int(big > 5) + int(big > 15) + int(big > 30)
        return (grade / 3)

    def weekendGrade():
        grade = int(row["is_weekend"] == 1) + int(row["weekday"] == 4)
        return (grade / 2)

    def diversityGrade():
        active_categories = int(row["concert"] > 0) + int(row["festival"] > 0) + \
                            int(row["theater"] > 0) + int(row["exhibition"] > 0) + \
                            int(row["party"] > 0)
        grade = int(active_categories > 1) + int(active_categories > 3)
        return (grade / 2)

    final_grade = eventCountGrade() + bigEventsGrade() + weekendGrade() + diversityGrade()
    final_grade /= 4
    final_grade += uniform(-0.2, 0.2)  # add random variety
    final_grade = min(final_grade, 1.0)  # upper limit
    final_grade = max(final_grade, 0.0)  # lower limit
    final_grade = round(final_grade, 2)  # decimal point limit
    return final_grade