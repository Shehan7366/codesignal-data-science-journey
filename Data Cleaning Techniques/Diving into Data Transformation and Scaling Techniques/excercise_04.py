# Import the necessary libraries
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# Load data
titanic_df = sns.load_dataset("titanic").dropna()

# Initialize the scalers
std_scaler = StandardScaler()
min_max_scaler = MinMaxScaler()
robust_scaler = RobustScaler()

# Transform 'age' with Standard Scaler
titanic_df['age_std'] = std_scaler.fit_transform(titanic_df[['age']])

# TODO: Apply the appropriate scaling techniques to the 'fare' column.

# Print the summary statistics of the transformed dataset
print(titanic_df.describe())