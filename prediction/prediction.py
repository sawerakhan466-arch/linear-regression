
# ==========================================
# STUDENT PERFORMANCE PREDICTION
# ==========================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import joblib
import os


# STEP 2: LOAD TRAINED MODEL

model_path = "../modeling/Model_Results/Linear_Regression.pkl"

model = joblib.load(model_path)

print("\nModel Loaded Successfully!")


# STEP 3: TAKE INPUT FROM USER

print("\n========== STUDENT DETAILS ==========")

hours = float(input("Enter Hours Studied: "))

previous_scores = float(input("Enter Previous Scores: "))

activities = input(
    "Extracurricular Activities (Yes/No): "
).strip().title()

sleep_hours = float(input("Enter Sleep Hours: "))

question_papers = int(
    input("Enter Sample Question Papers Practiced: ")
)


# STEP 4: CREATE INPUT DATAFRAME

new_student = pd.DataFrame({

    "Hours Studied": [hours],

    "Previous Scores": [previous_scores],

    "Extracurricular Activities": [activities],

    "Sleep Hours": [sleep_hours],

    "Sample Question Papers Practiced": [question_papers]

})


# STEP 5: MAKE PREDICTION

prediction = model.predict(new_student)


# STEP 6: DISPLAY RESULT

print("\n========== PREDICTION RESULT ==========")

print(
    "Predicted Performance Index:",
    round(prediction[0], 2)
)

print("\nPrediction Completed Successfully!")
