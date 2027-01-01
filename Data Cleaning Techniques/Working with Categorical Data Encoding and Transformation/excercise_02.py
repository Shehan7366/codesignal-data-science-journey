# Import necessary libraries
import pandas as pd
import seaborn as sns

# Load dataset
titanic_df = sns.load_dataset('titanic')

# Display unique categories in 'who' and 'embark_town'
print(titanic_df['who'].unique())
print(titanic_df['embark_town'].unique())

# Label Encoding for 'who'
titanic_df['who_encoded'] = pd.factorize(titanic_df['who'])[0]
print(titanic_df[['who', 'who_encoded']].head())

# One-Hot Encoding for 'embark_town'
encoded_town = pd.get_dummies(titanic_df['embark_town'], prefix='embarked')
titanic_df = pd.concat([titanic_df, encoded_town], axis=1)
print(titanic_df[['embark_town', 'embarked_Cherbourg', 'embarked_Queenstown', 'embarked_Southampton']].head())