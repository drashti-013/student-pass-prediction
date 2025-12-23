"""
Student Pass Prediction using Machine Learning
Algorithm: Logistic Regression
Description: Predicts whether a student will pass or fail based on marks.
"""

from sklearn.linear_model import LogisticRegression

# Training data
marks=[[23],[45],[67],[89],[70]]
result=[0,1,1,1,1]

#create model
model=LogisticRegression()

#train Model
model.fit(marks,result)

#new data for prediction
user_marks=int(input("Enter student marks: "))
if user_marks < 0 or user_marks > 100:
    print("Please enter valid marks")
    exit()
new_marks=[[user_marks]]

# predict_proba() returns probabilities for both classes:
# [probability_of_fail, probability_of_pass]
probability = model.predict_proba(new_marks)
print(f"Probability of passing: {probability[0][1]:.2f}")

if probability[0][1] >= 0.5:
    print(f"Student with marks {new_marks[0][0]} has PASSED")
else:
    print(f"Student with marks {new_marks[0][0]} has FAILED")


#Logistic Regression uses a special function called Sigmoid.
#Sigmoid formula:
# σ(z) = 1 / (1 + e^(-z))
# What Sigmoid does:
# Converts any value into 0 to 1
# Perfect for probability
# Example:
# Output = 0.8 → Pass
# Output = 0.2 → Fail