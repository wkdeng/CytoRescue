import os
import pandas as pd
from sklearn.utils import resample
import numpy as np
import sys

if len(sys.argv)>1:
    match_=sys.argv[1]
else:
    match_=False
files=os.listdir('data/cases/')
dfs=[]
# collated=pd.read_csv('data/cases/{}'.format(files[0]))
sample_size=[]
for file_ in files:
    if 'Nuc_RM101_2' in file_ or '8-CST-0892' in file_:
        print('skip: %s'%file_)
        continue
    print('Appending: %s'%file_)
    dfs.append(pd.read_csv('data/cases/{}'.format(file_)))
    sample_size.append(len(dfs[-1]))

if match_:
    print('Matching sample size')
    target_sample_size=int(np.mean(sample_size))
    for df in dfs:
        df=resample(df,replace=True,n_samples=target_sample_size,random_state=42)

print('Concatenating')
collated=pd.concat(dfs)
print('Shuffling')
collated=collated.sample(frac=1,random_state=42)
print('Writing')
collated.to_csv('data/collated.csv',sep='\t')
print('Done')