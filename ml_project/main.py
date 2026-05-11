import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df = pd.read_csv("data_sets/HR_data.csv")

print(df.head())


df['Department'] = df['Department'].astype('category').cat.codes

df['salary'] = df['salary'].astype('category').cat.codes


X = df[['satisfaction_level']]

y = df['left']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()


model.fit(X_train, y_train)

print("Model Training Completed")

prediction = model.predict([[0.7]])

print("Prediction :", prediction)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy :", accuracy)


plt.scatter(X, y)


X_sorted = X.sort_values(by='satisfaction_level')


plt.plot(
    X_sorted,
    model.predict_proba(X_sorted)[:, 1],
    color='red'
)

plt.xlabel("Satisfaction Level")

plt.ylabel("Employee Left")

plt.title("Logistic Regression Best Fit Curve")

plt.show()