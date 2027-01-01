
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("churn.csv")

# Separate input and output
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Task 2 completed successfully!")
