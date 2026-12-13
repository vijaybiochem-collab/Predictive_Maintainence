# for data manipulation
import pandas as pd
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split

df = pd.read_csv("Predictive_Maintainence/data/engine_data.csv")
print("Dataset loaded successfully.")

# Define the target variable for the classification task
target = "Engine Condition"

# List of numerical features in the dataset (excluding CustomerID and ProdTaken)
numeric_features = [
    "engine_rpm",                      #The number of revolutions per minute (RPM) of the engine, indicating engine speed. It is defined in Revolutions per Minute (RPM).
    "lub_oil_pressure",                #The pressure of the lubricating oil in the engine, essential for reducing friction and wear. It is defined in bar or kilopascals (kPa)
    "fuel_pressure",                   #The pressure at which fuel is supplied to the engine, critical for proper combustion. It is defined in bar or kilopascals (kPa)
    "coolant_pressure",   #The pressure of the engine coolant, affecting engine temperature regulation. It is defined in bar or kilopascals (kPa)
    "lub_oil_temp",        #The temperature of the lubricating oil, which impacts viscosity and engine performance. It is defined in degrees Celsius (°C).
    "coolant_temp",    #The temperature of the engine coolant, crucial for preventing overheating. It is defined in degrees Celsius (°C).

]

categorical_features = [
    "Engine Condition",
]

# Define predictor matrix (X) using selected numeric and categorical features
X = df[numeric_features]

# Define target variable
y = df[target]

# Split the dataset into training and test sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y,              # Predictors (X) and target variable (y)
    test_size=0.2,
    random_state=42,
    stratify=y,
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)
