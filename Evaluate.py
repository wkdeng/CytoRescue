import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal, kl_divergence
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import os
import scipy.stats as stats
import seaborn as sns
import ZINB_VAE
from ZINB_VAE import GuidedZINBVAE
import umap.umap_ as umap # package umap-learn
import sys
import warnings
warnings.filterwarnings('ignore')

def predict_and_compare_overall(model,device_idx='cuda:0'):
    # device_idx='cuda:5'
    device = torch.device(device_idx if torch.cuda.is_available() else "cpu")
    model=model.to(device)
    for file_ in os.listdir('data/cases'):
        print(f'Comparing {file_}...')
        df=pd.read_csv(f'data/cases/{file_}',sep=',')
        sample=file_.split('.')[0]
        
        df_X_=df.source_values.str.split(',', expand=True).astype(int)
        df_Y_=df.target_values.str.split(',', expand=True).astype(int)
        
        features=pd.read_csv('data/features.txt', header=None).values.flatten()
        refined_features=pd.read_csv('data/features_refined.txt',header=None).values.flatten()
        df_X_.columns=features
        df_Y_.columns=features

        df_X_=df_X_.loc[:,refined_features]
        df_Y_=df_Y_.loc[:,refined_features]  
        # df_X_=df_X_.loc[:,~df_X_.columns.str.contains('MT-')]
        # df_Y_=df_Y_.loc[:,~df_Y_.columns.str.contains('MT-')]
        
        scale_to=10000
        scale_factors=df_X_.sum(axis=1)/scale_to
        df_X_=df_X_.div(scale_factors, axis=0)
        scale_factors=df_Y_.sum(axis=1)/scale_to
        df_Y_=df_Y_.div(scale_factors, axis=0)
        df_X_=np.log1p(df_X_)
        df_Y_=np.log1p(df_Y_)
        
        feature_X=df_X_.mean(axis=0)
        feature_Y=df_Y_.mean(axis=0)
        
        if 'Nuc_RM' in file_:
            target_gene_list='data/ROSMAP/dam_genes.txt'
        else:
            target_gene_list=None
        draw_overall_scatter(feature_X,feature_Y,f'data/figures/{sample}_before.pdf',df_X_.columns,target_gene_list=target_gene_list,sample_tag=f'{sample}\tBefore')
        
        predicted=ZINB_VAE.predict_integer_counts(model,df_X_,device_idx)
        predicted_values=pd.DataFrame(predicted)
        predicted_values.columns=df_X_.columns
        
        scale_to=10000
        scale_factors=predicted_values.sum(axis=1)/scale_to
        predicted_values=predicted_values.div(scale_factors, axis=0)
        predicted_values=np.log1p(predicted_values)
        feature_X=predicted_values.mean(axis=0)
        
        draw_overall_scatter(feature_X,feature_Y,f'data/figures/{sample}_after.pdf',df_X_.columns,target_gene_list=target_gene_list,xlabel='log normalized corrected expression',sample_tag=f'{sample}\tAfter')


def draw_overall_scatter(feature_X,feature_Y,file_path,features,xlabel='log normalized snRNA-seq expression',
                         ylabel='log normalized scRNA-seq expression',
                         target_gene_list='data/ROSMAP/dam_genes.txt',
                         sample_tag='Sample'):
    
    if target_gene_list is None:
        dam_genes=[]
    else:
        dam_genes=pd.read_csv(target_gene_list,header=None).values.flatten()
    
    correlation_coefficient_np = np.corrcoef(feature_X, feature_Y)[0, 1]
    print(f'{sample_tag}\t{correlation_coefficient_np}',file=open('data/figures/pcc_all.txt','a'))
    fig, ax = plt.subplots(figsize=(8, 8))
    
    colors = []
    edgecolors=[]
    dam_idxes=[]
    other_idxes=[]
    size_idxes=[]
    for i in range(len(feature_X)):
        if feature_Y[i] > feature_X[i] + 1:       # Points above y=x+1
            colors.append('fuchsia')
        elif feature_Y[i] < feature_X[i] - 1:     # Points below y=x-1
            colors.append('cyan')
        else:                     # Points in between
            colors.append('gray')
        # Create scatter plot with custom dot size
        
        if features[i] in dam_genes:
            edgecolors.append('black')
            size_idxes.append(20)
            dam_idxes.append(i)
        else:
            edgecolors.append(colors[-1])
            size_idxes.append(40)
            other_idxes.append(i)
            
    layer1_x=[feature_X[i] for i in other_idxes]
    layer1_y=[feature_Y[i] for i in other_idxes]
    layer1_color=[colors[i] for i in other_idxes]
    layer1_edgecolor=[edgecolors[i] for i in other_idxes]
    ax.scatter(layer1_x,layer1_y, s=10, color=layer1_color, alpha=0.7, edgecolors=layer1_edgecolor, label="Data points")  # s=100 sets dot size
    
    if len(dam_idxes) >0:
        layer2_x=[feature_X[i] for i in dam_idxes]
        layer2_y=[feature_Y[i] for i in dam_idxes]
        layer2_color=[colors[i] for i in dam_idxes]
        layer2_edgecolor=[edgecolors[i] for i in dam_idxes]
        layer2_size=[size_idxes[i] for i in dam_idxes]
        ax.scatter(layer2_x,layer2_y, s=layer2_size, color=layer2_color, alpha=0.7, edgecolors=layer2_edgecolor, label="Data points")  # s=100 sets dot size
    
    # Generate x values for lines
    x_line = np.linspace(0, 5, 100)
    
    # Plot lines
    ax.plot(x_line, x_line + 1, 'r--', label='y = x + 1')
    # ax.plot(x_line, x_line + 0.5, 'g--', label='y = x + 0.5')
    ax.plot(x_line, x_line - 1, 'b--', label='y = x - 1')
    # ax.plot(x_line, x_line - 0.5, 'm--', label='y = x - 0.5')
    ax.plot(x_line, x_line, 'k--', label='y = x ')
    
    # Set axis limits
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    
    # Add axis labels
    # ax.set_xlabel(xlabel)
    # ax.set_ylabel(ylabel)
    
    # for i in range(len(feature_X)):
    #     if (feature_Y[i] < feature_X[i] - 1 or feature_Y[i] > feature_X[i] + 1 ) and features[i] in dam_genes:  # Condition for points below y = x + 1
    #         ax.text(feature_X[i], feature_Y[i], features[i], fontsize=10, ha='right', color='red')
    
    # Show legend
    # ax.legend()
    # plt.text(0.05, 0.95, f'Pearson\'s r = {correlation_coefficient_np:.4f}', 
    #      transform=plt.gca().transAxes,
    #      fontsize=12, 
    #      verticalalignment='top')
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.spines['left'].set_linewidth(2)   # Y-axis spine thickness
    ax.spines['bottom'].set_linewidth(2) # X-axis spine thickness
    ax.tick_params(width=2)
    # Save figure as PDF
    plt.savefig(file_path, format="pdf", bbox_inches="tight")  # Save as PDF
    plt.savefig(file_path+'.jpg', dpi=300, format="jpg", bbox_inches="tight")  # Save as PDF
    

def create_zinb_qq_plot(counts, pi, mu, theta, ax=None, title=None):
    """
    Create Q-Q plot comparing counts to expected ZINB distribution
    
    Parameters:
    counts: array of count values
    pi, mu, theta: Can be arrays same length as counts, or single scalar values
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    # Convert scalar parameters to arrays if needed
    n = len(counts)
    if np.isscalar(pi) or len(pi) == 1:
        pi = np.full(n, float(pi))
    if np.isscalar(mu) or len(mu) == 1:
        mu = np.full(n, float(mu))
    if np.isscalar(theta) or len(theta) == 1:
        theta = np.full(n, float(theta))
        
    # Ensure all arrays have the same length
    assert len(pi) == n, f"Pi length ({len(pi)}) doesn't match counts length ({n})"
    assert len(mu) == n, f"Mu length ({len(mu)}) doesn't match counts length ({n})"
    assert len(theta) == n, f"Theta length ({len(theta)}) doesn't match counts length ({n})"
    
    # Sort the empirical data
    sorted_counts = np.sort(counts)
    
    # Calculate probabilities for quantiles
    p = np.arange(1, n+1) / (n+1)
    
    # Use average parameter values for the theoretical distribution
    avg_pi = np.mean(pi)
    avg_mu = np.mean(mu)
    avg_theta = np.mean(theta)
    
    # For the ZINB distribution
    zero_prob = avg_pi
    nonzero_p = (p - zero_prob) / (1 - zero_prob)
    nonzero_p = np.clip(nonzero_p, 0.001, 0.999)
    
    # Generate theoretical quantiles
    nb_dist = stats.nbinom(n=avg_theta, p=avg_theta/(avg_theta+avg_mu))
    theoretical_q = np.zeros_like(p)
    
    # Points below zero_prob get zeros
    theoretical_q[p <= zero_prob] = 0
    
    # Points above zero_prob get NB quantiles
    mask = p > zero_prob
    theoretical_q[mask] = nb_dist.ppf(nonzero_p[mask])
    
    # Plot the Q-Q plot
    ax.scatter(theoretical_q, sorted_counts, alpha=0.6, s=30)
    
    # Add y=x line
    max_val = max(np.max(theoretical_q), np.max(sorted_counts))
    ax.plot([0, max_val], [0, max_val], 'k--', label='y = x')
    
    ax.set_xlabel('Theoretical Quantiles (ZINB Distribution)')
    ax.set_ylabel('Empirical Quantiles (Counts)')
    if title:
        ax.set_title(title)
    else:
        ax.set_title('Q-Q Plot: Counts vs ZINB Distribution')
    ax.legend()
    
    return ax


def get_zinb_params(model, data):
    """
    Extract ZINB parameters from model for given data
    
    Returns:
        dict: Contains 'pi', 'mu', 'theta', and 'z' (latent)
    """
    # Run data through model
    model.eval()
    with torch.no_grad():
        mean, disp, pi, mu_latent, logvar, z, y_pred = model(data)
        theta=1.0/disp
        pi_np = pi.cpu().numpy()
        mu_np = mean.cpu().numpy()
        theta_np = theta.cpu().numpy()
        z=z.cpu().numpy()
        mu_latent=mu_latent.cpu().numpy()
        y_pred=y_pred.cpu().numpy()
        # Extract parameters according to your model architecture
        params = {
            'pi': pi_np,        # Zero-inflation parameter
            'mu': mu_np,        # Mean parameter
            'theta': theta_np,  # Dispersion parameter
            'z': z,           # Latent representation
            'latent_mu':mu_latent,
            'y_pred':y_pred
        }
    
    return params


def plot_cluster_scatter(embedding,samples,file_path,title):
    # UMAP for visualization (better than t-SNE for preserving global structure)
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    umap_embedding = reducer.fit_transform(embedding)
    
    # Convert string sample types to numeric indices
    unique_samples = np.unique(samples)
    sample_to_num = {sample: i for i, sample in enumerate(unique_samples)}
    sample_nums = np.array([sample_to_num[s] for s in samples])
    
    # Create a colormap with enough colors
    cmap = plt.cm.get_cmap('tab20', len(unique_samples))
    
    # Create the plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        umap_embedding[:, 0], 
        umap_embedding[:, 1], 
        c=sample_nums,  # Use numeric indices for coloring
        cmap=cmap, 
        s=1, 
        alpha=0.7
    )
    
    # Create custom legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                markerfacecolor=cmap(i), markersize=8, label=sample) 
                    for i, sample in enumerate(unique_samples)]
    
    plt.legend(handles=legend_elements, 
            title="Samples", 
            loc="upper right", 
            bbox_to_anchor=(1.15, 1))
    
    plt.title(title)
    plt.savefig(file_path, dpi=300, bbox_inches='tight')

def evaluate_clustering(model,device_idx='cuda:0',sample_list=None,sample_list_name=None):
    sample_meta=pd.read_csv('data/sample_meta.csv',sep='\t',index_col=0).to_dict()
    type_dict=sample_meta['Type']
    patient_dict=sample_meta['Patient_ID']

    device = torch.device(device_idx if torch.cuda.is_available() else "cpu")
    model=model.to(device)
    df_X_=None
    df_Y_=None
    samples_org=[]
    # orders=[]
    celltypes_org=[]
    count=0
    for file_ in os.listdir('data/cases'):
        # file_='Nuc_RM101_2.raw.tsv.gz_extracted_counts.csv'
        df=pd.read_csv(f'data/cases/{file_}',sep=',')
        
        sample=file_.split('.')[0].replace('_extracted_counts','')
        if sample_list is None or sample in sample_list:
            samples_org.extend([sample]*len(df))
            if file_.startswith('Nuc_RM'):
                celltypes_org.extend(['Microglia']*len(df))
            else:
                ct_anno=pd.read_csv(f'data/cell_types/{sample}_meta.csv',sep=',',index_col=0)
                # print(ct_anno.head())
                celltypes_org.extend(ct_anno.loc[df.source_cell,'predicted.id'].astype(str))
                print(celltypes_org[-10:])
            
            # orders.extend([count]*len(df))
            count+=1
            if df_X_ is None:
                df_X_=df.source_values.str.split(',', expand=True).astype(int)
                df_Y_=df.target_values.str.split(',', expand=True).astype(int)
            else:
                df_X_=pd.concat([df_X_,df.source_values.str.split(',', expand=True).astype(int)])
                df_Y_=pd.concat([df_Y_,df.source_values.str.split(',', expand=True).astype(int)])
    
    meta_df=pd.DataFrame({'Sample':samples_org,'CellType':celltypes_org})
    samples=meta_df.loc[meta_df.CellType!='nan','Sample'].values
    print('Data loaded, cleaning...')
    features=pd.read_csv('data/features.txt', header=None).values.flatten()
    refined_features=pd.read_csv('data/features_refined.txt',header=None).values.flatten()
    df_X_.columns=features
    df_Y_.columns=features

    # df_X_=df_X_.loc[:,~df_X_.columns.str.contains('MT-')]
    # df_Y_=df_Y_.loc[:,~df_Y_.columns.str.contains('MT-')]
    df_X_=df_X_.loc[:,refined_features]
    df_Y_=df_Y_.loc[:,refined_features]

    nan_list=[x!='nan' for x in celltypes_org]
    print('Cell type assigned %s/%s'%(sum(nan_list),len(celltypes_org)))
    df_X_=df_X_.loc[nan_list,:]
    df_Y_=df_Y_.loc[nan_list,:]
    celltypes=[x for x in celltypes_org if x!='nan']

    df_X_tensor=torch.FloatTensor(df_X_.values)
    df_X_tensor=df_X_tensor.to(device)
    params=get_zinb_params(model,df_X_tensor)

    latent_rep = params['z']
    sample_list_apdx='_' + sample_list_name if sample_list_name else ''
    # latent_mean = params['latent_mu']
    plot_cluster_scatter(latent_rep,[type_dict[x] for x in samples],f'data/figures/latent_umap_by_sample_type{sample_list_apdx}.pdf','UMAP of Latent Space by Sample Type')
    plot_cluster_scatter(latent_rep,[patient_dict[x] for x in samples],f'data/figures/latent_umap_by_patient{sample_list_apdx}.pdf','UMAP of Latent Space by Patient')
    plot_cluster_scatter(latent_rep,celltypes,f'data/figures/latent_umap_by_CT{sample_list_apdx}.pdf','UMAP of Latent Space by Cell Type')
    plot_cluster_scatter(latent_rep,samples,f'data/figures/latent_umap_by_sample{sample_list_apdx}.pdf','UMAP of Latent Space by Sample')

    df_Y_umap=df_Y_.copy()
    scale_to=10000
    scale_factors=df_Y_umap.sum(axis=1)/scale_to
    df_Y_umap=df_Y_umap.div(scale_factors, axis=0)
    df_Y_umap=np.log1p(df_Y_umap)
    plot_cluster_scatter(df_Y_umap,samples,f'data/figures/scrna_umap_by_sample{sample_list_apdx}.pdf','UMAP of scRNA GEX by Sample')
        
    df_X_umap=df_X_.copy()
    scale_to=10000
    scale_factors=df_X_umap.sum(axis=1)/scale_to
    df_X_umap=df_X_umap.div(scale_factors, axis=0)
    df_X_umap=np.log1p(df_X_umap)
    plot_cluster_scatter(df_X_umap,samples,f'data/figures/before_umap_by_sample.pdf','UMAP of Original GEX by Sample')
    plot_cluster_scatter(df_X_umap,[patient_dict[x] for x in samples],f'data/figures/before_umap_by_patient{sample_list_apdx}.pdf','UMAP of Original GEX by Patient')
    plot_cluster_scatter(df_X_umap,celltypes,f'data/figures/before_umap_by_CT{sample_list_apdx}.pdf','UMAP of Original GEX by Cell Type')
    plot_cluster_scatter(df_X_umap,[type_dict[x] for x in samples],f'data/figures/before_umap_by_sample_type{sample_list_apdx}.pdf','UMAP of Original GEX by Sample Type')

    pred_gex=ZINB_VAE.predict_integer_counts(model,df_X_,device_idx)
    pred_gex=pd.DataFrame(pred_gex)
    pred_gex.columns=df_X_.columns
    scale_factors=pred_gex.sum(axis=1)/scale_to
    pred_gex=pred_gex.div(scale_factors, axis=0)
    pred_gex=np.log1p(pred_gex)
    plot_cluster_scatter(pred_gex,samples,f'data/figures/after_umap_by_sample{sample_list_apdx}.pdf','UMAP of Adjusted GEX by Sample')
    plot_cluster_scatter(pred_gex,[patient_dict[x] for x in samples],f'data/figures/after_umap_by_patient{sample_list_apdx}.pdf','UMAP of Adjusted GEX by Patient')
    plot_cluster_scatter(pred_gex,celltypes,f'data/figures/after_umap_by_CT{sample_list_apdx}.pdf','UMAP of Adjusted GEX by Cell Type')
    plot_cluster_scatter(pred_gex,[type_dict[x] for x in samples],f'data/figures/after_umap_by_sample_type{sample_list_apdx}.pdf','UMAP of Adjusted GEX by Sample Type')

def get_predicted_counts4ARI(model,device_idx='cuda:0',sample_list=None,sample_list_name=None):
    device = torch.device(device_idx if torch.cuda.is_available() else "cpu")
    model=model.to(device)
    features=pd.read_csv('data/features.txt', header=None).values.flatten()
    refined_features=pd.read_csv('data/features_refined.txt',header=None).values.flatten()
    for file_ in os.listdir('data/cases'):
        # file_='Nuc_RM101_2.raw.tsv.gz_extracted_counts.csv'
        df=pd.read_csv(f'data/cases/{file_}',sep=',')
        
        sample=file_.split('.')[0].replace('_extracted_counts','')
        if sample_list is None or sample in sample_list:
            # orders.extend([count]*len(df))
            df_X_=df.source_values.str.split(',', expand=True).astype(int)
            df_X_.index=df.source_cell

        print(f'Data loaded for sample {sample}, cleaning...')
        df_X_.columns=features
        df_X_=df_X_.loc[:,refined_features]
        pred_gex=ZINB_VAE.predict_integer_counts(model,df_X_,device_idx)
        pred_gex=pd.DataFrame(pred_gex)
        pred_gex.columns=df_X_.columns
        pred_gex.index=df_X_.index
        pred_gex.to_csv(f'data/predicted_cases/{sample}_pred.csv',sep='\t',index=True,header=True)

if __name__=='__main__':
    if len(sys.argv)>=2:
        model=sys.argv[1]
    else:
        model='data/model_14717_64_512-256_0.7_30.pt'
    model=torch.load(model,weights_only=False)
    # predict_and_compare_overall(model,device_idx='cuda:0')
    # evaluate_clustering(model,device_idx='cuda:0')
    get_predicted_counts4ARI(model,device_idx='cuda:0')
    # evaluate_clustering(model,sample_list=['Nuc_RM77_1','Nuc_RM77_2','Nuc_RM95_1','Nuc_RM95_2','Nuc_RM102_1','Nuc_RM102_2','Nuc_RM101_2'],sample_list_name='AD_Mic')
