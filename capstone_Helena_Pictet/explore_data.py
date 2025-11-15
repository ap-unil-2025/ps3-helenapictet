import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Use the absolute path in the cloud environment
csv_path = "/files/capstone_Helena_Pictet/data/raw/listings_2.csv"
df = pd.read_csv(csv_path)


# Basic exploration commands

df.shape           # (rows, columns)

# Data Preprocessing - Identify variable types
print("\nDATA TYPES OVERVIEW")
print("="*50)
obj = (df.dtypes == 'object')
object_cols = list(obj[obj].index)
print("Categorical variables:",len(object_cols))

int_ = (df.dtypes == 'int')
num_cols = list(int_[int_].index)
print("Integer variables:",len(num_cols))

fl = (df.dtypes == 'float')
fl_cols = list(fl[fl].index)
print("Float variables:",len(fl_cols))

# Exploratory Data Analysis (EDA)

### Step 1: Data Cleaning
#all the names of the columns in the dataset
all_id_name = df.columns.tolist()
print("\nCOLUMN NAMES IN THE DATASET")
print("="*50)
print(all_id_name)  

