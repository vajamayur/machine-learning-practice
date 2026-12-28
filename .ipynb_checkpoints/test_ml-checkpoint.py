import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Sample dataset
data = {
    "Hours": [1, 2, 3, 4, 5],
    "Marks": [20, 40, 50, 70, 90]
}

df = pd.DataFrame(data)

print(df)

# Train ML model
X = df[["Hours"]]
y = df["Marks"]

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[6]])

print("Predicted marks:", prediction[0])

# Visualization
sns.scatterplot(data=df, x="Hours", y="Marks")
plt.show()