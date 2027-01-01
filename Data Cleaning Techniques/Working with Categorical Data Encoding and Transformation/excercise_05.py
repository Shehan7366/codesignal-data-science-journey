# Import necessary libraries
import pandas as pd
import seaborn as sns

# TODO: Load the Titanic dataset into a variable named titanic_df
titanic_df = sns.load_dataset('titanic')
print(titanic_df['alone'].unique())

# TODO: Apply Label Encoding to the 'deck' column and add the result as a new column 'deck_encoded' in the dataset


# TODO: Use One-Hot Encoding on the 'alone' column and concatenate the resultant DataFrame to the main titanic_df
