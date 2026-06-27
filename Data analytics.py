import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ssl

# -------------------------------------------------------------------------
# FIX FOR SSL CERTIFICATE ERROR: This tells Python to ignore the certificate check
# -------------------------------------------------------------------------
ssl._create_default_https_context = ssl._create_unverified_context

# -------------------------------------------------------------------------
# STEP 1: Load the Dataset
# -------------------------------------------------------------------------
print("--- Step 1: Loading Data ---")
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Look at the first 5 rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# -------------------------------------------------------------------------
# STEP 2: Data Cleaning (Handling Missing Values)
# -------------------------------------------------------------------------
print("\n--- Step 2: Data Cleaning ---")
print("\nMissing values per column before cleaning:")
print(df.isnull().sum())

# 1. Fill missing values in 'Age' with the median age
df['Age'] = df['Age'].fillna(df['Age'].median())

# 2. Fill missing values in 'Embarked' with the most common entry ('S')
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# 3. Drop 'Cabin' column because too much data (77%) is missing
df = df.drop(columns=['Cabin'])

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# -------------------------------------------------------------------------
# STEP 3: EDA - Summary Statistics
# -------------------------------------------------------------------------
print("\n--- Step 3: Exploratory Data Analysis ---")
print("\nBasic Summary Statistics for Numerical Columns:")
print(df.describe())

# -------------------------------------------------------------------------
# STEP 4: Finding Patterns & Trends (Visualizations)
# -------------------------------------------------------------------------
print("\nGenerating charts to find patterns...")

# Trend 1: Did Gender affect Survival rates?
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Sex', hue='Survived', palette='Set2')
plt.title('Survival Count by Gender')
plt.xlabel('Gender')
plt.ylabel('Passenger Count')
plt.legend(['Died', 'Survived'])
plt.show()

# Trend 2: Did Passenger Class affect Survival?
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Pclass', hue='Survived', palette='viridis')
plt.title('Survival Count by Ticket Class')
plt.xlabel('Passenger Class')
plt.ylabel('Passenger Count')
plt.legend(['Died', 'Survived'])
plt.show()

# Trend 3: Age Distribution of Survivors vs Non-Survivors
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='Age', hue='Survived', multiple='stack', kde=True, palette='magma', bins=30)
plt.title('Age Distribution stacked by Survival Status')
plt.xlabel('Age')
plt.ylabel('Count')
plt.legend(['Survived', 'Died'])
plt.show()
