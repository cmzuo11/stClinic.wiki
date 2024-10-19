Here, we present our re-analysis of 24 slices comprising 14 primary colorectal cancers (CRCs) and 10 liver metastases (LMs) from previous studies: Villemin et al. (Nucleic Acids Research, 2023), Valdeolivas et al. (npj Precision Oncology, 2024), Wu et al. (Cancer Discovery, 2022), Garbarino et al. (Aging Cell, 2023), and Wang et al. (Science Advances, 2023). The processed data can be accessed at https://drive.google.com/file/d/1QsQIT0-iwcWBFzUBcLUPKYuSnSBxfaME/view?usp=drive_link.  

This tutorial demonstrates how to integrate and identify spatial domains and identified clincialy-related domins using stClinic model. If you are interested in using the trained models presented in our paper, please visit the following link: https://github.com/cmzuo11/stClinic/blob/main/Datasets/CRCLM/integrated_adata_CRCLM24.h5ad.

# Preparation
```
import os
import anndata
import scanpy as sc
import random
import torch
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
import re
import stClinic as stClinic

from pathlib import Path

warnings.filterwarnings("ignore")
```
```
#Set seed
seed    = 666
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
```
```
#Set parameters
used_device   = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
parser        = stClinic.parameter_setting()
args          = parser.parse_args()
args.out_dir  = args.input_dir + 'stClinic/'
Path(args.out_dir).mkdir(parents=True, exist_ok=True)
```
# Load data
```
def extract_number(s):
    first_sort = int(re.findall(r'\d+', s)[0])
    second_sort = int(re.findall(r'\d+', s)[1])
    return (first_sort, second_sort)

rad_list    = [100, 40, 250, 50, 200]
source_ids  = ['Villemin et al', 'Valdeolivas et al', 'Wu et al', 'Garbarino et al', 'Wang et al']
print(source_ids)
Batch_list  = []
adj_list    = []
section_ids = []

idx = 0
for source_id, rad in zip(source_ids, rad_list):

    input_dir = os.path.join(args.input_dir, source_id)

    for type in ['CRC', 'LM']:

        h5ad_list = [h5ad_file for h5ad_file in os.listdir(input_dir) if type in h5ad_file]
        h5ad_list = sorted(h5ad_list, key=extract_number)

        if len(h5ad_list) > 0:
            print(h5ad_list)

            for ad in h5ad_list:
                idx += 1

                # Read h5ad file
                subset_dir = os.path.join(input_dir, ad)
                adata = sc.read_h5ad(subset_dir)
                adata.var_names_make_unique(join='++')
                adata.obs['batch_name_idx'] = idx

                # Set sample label
                if type=='CRC':
                    adata.obs['type'] = 'Primary'
                else:
                    adata.obs['type'] = 'Metastasis'

                # Make spot name unique
                adata.obs_names = [x + '_' + source_id[:-6] + '_' + ad[:-5] for x in adata.obs_names]

                # Construct intra-edges
                stClinic.Cal_Spatial_Net(adata, rad_cutoff=rad)

                # Normalization
                sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=args.n_top_genes)
                sc.pp.normalize_total(adata, target_sum=1e4)
                sc.pp.log1p(adata)
                adata = adata[:, adata.var['highly_variable']]

                sc.tl.pca(adata, n_comps=10, random_state=seed)

                adj_list.append(adata.uns['adj'])
                Batch_list.append(adata)
                section_ids.append(idx)

# Concat scanpy objects
section_ids  = ['slice' + str(x) for x in section_ids]
adata_concat = anndata.concat(Batch_list, label="slice_name", keys=section_ids)
adata_concat.obs["batch_name"] = adata_concat.obs["slice_name"].astype('category')
```
# Construct unified graph
```
mnn_dict   = stClinic.create_dictionary_mnn(adata_concat, use_rep='X_pca', batch_name='batch_name', k=args.k)
adj_concat = stClinic.inter_linked_graph(adj_list, section_ids, mnn_dict)
adata_concat.uns['adj']      = adj_concat
adata_concat.uns['edgeList'] = np.nonzero(adj_concat)
```
# Run stClinic for multi-slice integration
```
# centroids_num = estimate_k(adata_concat.X.T)
centroids_num = 8
adata_concat  = stClinic.train_stClinic_model(adata_concat, n_centroids=centroids_num, lr=args.lr_integration/14, device=used_device)
```

Note that centroids_num is calculated using the function: centroids_num = estimate_k(adata_concat.X.T)
adata_concat.obsm['stClinic'] contains the spot/cell embeddings learned using the unsupervised stClinic method.

# Clustering, UMAP reduction, and visualziation
```
sc.pp.neighbors(adata_concat, use_rep='stClinic', random_state=seed)
sc.tl.louvain(adata_concat, resolution=1, random_state=seed)
with rc_context({'figure.figsize': (4, 3.25), 'figure.dpi': 200}):

    sc.pl.umap(adata_concat, color='batch_name',
                add_outline=True,  s=1,
                outline_width=(0.3, 0.05),
                legend_fontsize=12, 
                frameon=False)
```
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_umap-slice.png)
```
adata_concat.obs['louvain'] = adata_concat.obs['louvain'].astype('category')
cluster_color = ['#1F77B4', '#FF810E', '#279F68', '#D62728', '#AA40FC', '#935A4E', '#E377C2', '#B5BD61', '#98DF8A', '#AEC7E8', '#FFBB78', '#17BECF', '#FF9896']
cluster_color_dict = dict(zip(np.arange(0,13,1).astype(str), cluster_color))
adata_concat.uns['louvain_colors'] = [cluster_color_dict[x] for x in adata_concat.obs.louvain.cat.categories]

with rc_context({'figure.figsize': (4, 3.25), 'figure.dpi': 200}):

    sc.pl.umap(adata_concat, color='louvain',
               palette=cluster_color, 
               add_outline=True,
               outline_width=(0.8, 0.05),
               legend_fontsize=12, 
               frameon=False)
```
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_umap-cluster.png)
# Spatial domain visualization
```
import matplotlib.pyplot as plt

Batch_list = []
for section_id in section_ids:
    Batch_list.append(adata_concat[adata_concat.obs['batch_name'] == section_id])

idx = 0
for i in range(6):

    if i < 1:
        n_slice = 2
    elif i < 5:
        n_slice = 4
    else:
        n_slice = 6

    fig, ax = plt.subplots(1, n_slice, figsize=(45, 7), gridspec_kw={'wspace': 0.5, 'hspace': 0.1}, dpi=200)

    for j in range(n_slice):

        if (idx) < 2:
            spot_size = 65
            Batch_list[idx].obsm['spatial'][:, 0] = 10000 - Batch_list[idx].obsm['spatial'][:, 0]
            Batch_list[idx].obsm['spatial'][:, [0,1]] = Batch_list[idx].obsm['spatial'][:, [1,0]]
            Batch_list[idx].obsm['spatial'][:, 1] = 10000 - Batch_list[idx].obsm['spatial'][:, 1]
            Batch_list[idx].obsm['spatial'][:, 0] = 10000 - Batch_list[idx].obsm['spatial'][:, 0]

        elif (idx) < 10:
            spot_size = 25
        
        elif (idx) < 14:
            spot_size = 200

        elif (idx) < 18:
            spot_size = 32

            if (idx) == 15:
                Batch_list[idx].obsm['spatial'][:, 0] = 10000 - Batch_list[idx].obsm['spatial'][:, 0]
                Batch_list[idx].obsm['spatial'][:, [0,1]] = Batch_list[idx].obsm['spatial'][:, [1,0]]
                Batch_list[idx].obsm['spatial'][:, 1] = 10000 - Batch_list[idx].obsm['spatial'][:, 1]
                Batch_list[idx].obsm['spatial'][:, 0] = 10000 - Batch_list[idx].obsm['spatial'][:, 0]

        else:
            spot_size = 200
            Batch_list[idx].obsm['spatial'][:, 0] = 10000 - Batch_list[idx].obsm['spatial'][:, 0]
            Batch_list[idx].obsm['spatial'][:, [0,1]] = Batch_list[idx].obsm['spatial'][:, [1,0]]
            Batch_list[idx].obsm['spatial'][:, 1] = 10000 - Batch_list[idx].obsm['spatial'][:, 1]

        _sc_0 = sc.pl.spatial(Batch_list[idx], img_key=None, color=['louvain'], title=[''],
                    legend_fontsize=12, show=False, ax=ax[j], frameon=False,
                    spot_size=spot_size, legend_loc=None)

        idx += 1
```
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_spatial-domain.png)
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_spatial-domain1.png)
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_spatial-domain2.png)
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_spatial-domain3.png)
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_spatial-domain4-1.png)
![image](https://github.com/cmzuo11/stClinic/blob/main/image/crclm_spatial-domian5.png)