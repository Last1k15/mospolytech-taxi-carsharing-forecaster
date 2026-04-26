from numpy.random import uniform
def weather_grader(row):
    def feelsGrade():
        grade = int(row["feelslikemax"] < 15) + int(row["feelslikemin"] > -4) + int(row["dew"] < 20)
        return (grade / 3)

    def humidCloudGrade():
        print("AAA", row["humidity"])
        grade = int(30 <= row["humidity"] < 60) + int(row["cloudcover"] < 50) + int(row["visibility"] > 0.3)
        return (grade / 3)

    def precipGrade():
        grade = int(row["precipcover"] < 10) + int(row["precip"] < 2)
        return (grade / 2)

    def snowGrade():
        grade = int(row["snow"] < 8) + int(row["snowdepth"] < 10)
        return (grade / 2)

    def windGrade():
        grade = int(row["windspeed"] < 20) + int(row["windgust"] < 30)
        return (grade / 2)

    final_grade = feelsGrade() + humidCloudGrade() + precipGrade() + snowGrade() + windGrade()
    final_grade /= 5
    final_grade += uniform(-0.2, 0.2) # add random variety
    final_grade = min(final_grade, 1.0) # upper limit
    final_grade = max(final_grade, 0.0) # lower limit
    final_grade = round(final_grade, 2) # decimal point limit
    return final_grade

