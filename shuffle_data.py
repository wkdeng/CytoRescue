import os
import pandas as pd

final_df=None
for data_file in os.listdir('data/cases'):
    if 'RM101' in data_file:
        continue
    print(data_file)
    if final_df is None:
        final_df=pd.read_csv(f'data/cases/{data_file}',sep=',')
    else:
        final_df=pd.concat([final_df, pd.read_csv(f'data/cases/{data_file}',sep=',')])

final_df=final_df.sample(frac=1,random_state=42)
final_df.to_csv('data/collated.csv',sep='\t')