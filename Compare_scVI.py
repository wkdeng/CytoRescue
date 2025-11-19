import scanpy as sc
import scvi
import seaborn as sns
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import anndata as ad
import ZINB_VAE
from ZINB_VAE import GuidedZINBVAE
import Evaluate
import sys
import os

model=sys.argv[1]
# samples=['RM77_1','RM77_2','RM101_2','RM102_1','RM102_2','RM95_1','RM95_2']
model=torch.load(model,weights_only=False)
model=model.to('cuda:0')
features=pd.read_csv('data/features.txt', header=None).values.flatten()
refined_features=pd.read_csv('data/features_refined.txt',header=None).values.flatten()

# for sample in samples:
for file_ in os.listdir('data/cases/'):
    print('++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
    print(f'Processing {file_}...')
    sample='_'.join(file_.split('.')[0].split('_')[1:])
    if sample in ['RM102_1','4-CST-3018','RM95_2','RM101_2','RM77_1','RM102_2','10-CTT-0902','8-CTT-0893','10-CST-0901']:
        continue
    print('Sample name: %s'%sample)
    rm_df=pd.read_csv(f'data/cases/{file_}',sep=',')
    
    snrna=rm_df.loc[:,'source_values'].str.split(',',expand=True).astype(int)
    snrna.columns=features
    snrna=snrna.loc[:,refined_features] 
    snrna_adata=ad.AnnData(snrna)
    snrna_adata.layers['raw_counts'] = snrna_adata.X.copy()
    snrna_adata.layers["counts"] = snrna_adata.X.copy()  # preserve counts
    sc.pp.normalize_total(snrna_adata, target_sum=1e4)
    sc.pp.log1p(snrna_adata)
    snrna_adata.raw = snrna_adata  # freeze the state in `.raw`
    scvi.model.SCVI.setup_anndata(
        snrna_adata,
        layer="counts"
    )
    snrna_model = scvi.model.SCVI(snrna_adata)
    snrna_model.train()
    snrna_denoised = snrna_model.get_normalized_expression(snrna_adata, library_size=1e4)
    scale_to=10000
    scale_factors=snrna_denoised.sum(axis=1)/scale_to
    df_X_=snrna_denoised.div(scale_factors, axis=0)

    scrna=rm_df.loc[:,'target_values'].str.split(',',expand=True).astype(int)
    scrna.columns=features
    # scrna=scrna.loc[:,~scrna.columns.str.contains('MT-')]
    # snrna=snrna.loc[:,~snrna.columns.str.contains('MT-')]
    scrna=scrna.loc[:,refined_features]
    scrna_adata=ad.AnnData(scrna)
    scrna_adata.layers['raw_counts'] = scrna_adata.X.copy()
    scrna_adata.layers["counts"] = scrna_adata.X.copy()  # preserve counts
    sc.pp.normalize_total(scrna_adata, target_sum=1e4)
    sc.pp.log1p(scrna_adata)
    scrna_adata.raw = scrna_adata  # freeze the state in `.raw`
    scvi.model.SCVI.setup_anndata(
        scrna_adata,
        layer="counts"
    )
    scrna_model = scvi.model.SCVI(scrna_adata)
    scrna_model.train()
    scrna_denoised = scrna_model.get_normalized_expression(scrna_adata, library_size=1e4)

    scale_factors=scrna_denoised.sum(axis=1)/scale_to
    df_Y_=scrna_denoised.div(scale_factors, axis=0)
    df_X_=np.log1p(df_X_)
    df_Y_=np.log1p(df_Y_)
            
    feature_X=df_X_.mean(axis=0)
    feature_Y=df_Y_.mean(axis=0)

    if 'Nuc_RM' in file_:
        target_gene_list='data/ROSMAP/dam_genes.txt'
    else:
        target_gene_list=None
    Evaluate.draw_overall_scatter(feature_X,feature_Y,f'data/figures/{sample}_scvi.pdf',df_X_.columns,target_gene_list=target_gene_list,sample_tag=f'{sample}\tscVI')

    pred_gex=ZINB_VAE.predict_integer_counts(model,snrna,'cuda:0')
    pred_gex=pd.DataFrame(pred_gex)
    pred_gex.columns=snrna.columns

    rescue_adata=ad.AnnData(pred_gex)
    rescue_adata.layers['raw_counts'] = rescue_adata.X.copy()

    rescue_adata.layers["counts"] = rescue_adata.X.copy()  # preserve counts
    sc.pp.normalize_total(rescue_adata, target_sum=1e4)
    sc.pp.log1p(rescue_adata)
    rescue_adata.raw = rescue_adata  # freeze the state in `.raw`

    scvi.model.SCVI.setup_anndata(
        rescue_adata,
        layer="counts"
    )

    rescue_model = scvi.model.SCVI(rescue_adata)
    rescue_model.train()
    rescue_denoised = rescue_model.get_normalized_expression(rescue_adata, library_size=1e4)

    scale_to=10000
    scale_factors=rescue_denoised.sum(axis=1)/scale_to
    df_X_=rescue_denoised.div(scale_factors, axis=0)
    df_X_=np.log1p(df_X_)
            
    feature_X=df_X_.mean(axis=0)
    
    Evaluate.draw_overall_scatter(feature_X,feature_Y,f'data/figures/{sample}_rescue_scvi.pdf',df_X_.columns,target_gene_list=target_gene_list,sample_tag=f'{sample}\tCRscVI')   
