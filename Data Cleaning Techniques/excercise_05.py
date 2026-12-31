# Import required libraries
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

# TODO: Load the Titanic dataset
titanic = sns.load_dataset('titanic')

# TODO: Detect any missing values in the 'age' column and print the count
print(titanic.isnull().sum())

# TODO: Impute missing data in the 'age' column using backward fill
titanic['age'].fillna(titanic['age'].bfill(),inplace=True)

# TODO: After imputing, confirm whether there are still any missing values in the 'age' column and print the count
print(titanic.isnull().sum())

# TODO: Create a visualization of the missing data using seaborn's heatmap functionality
plt.figure(figsize=(10,9))
sns.heatmap(titanic.isnull(),cmap='viridis')
plt.show()