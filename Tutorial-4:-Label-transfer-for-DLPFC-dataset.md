Here, we present our re-label transfer knowledge from stClinic model trained on three slices (151673-151675) to slice 151676 in the human DLPFC dataset. The processed data can be accessed at https://github.com/cmzuo11/stClinic/tree/main/Datasets/DLPFC, where each slice, annotated with clusters, is included in its respective folder.

This tutorial demonstrates how to transfer labels to new query sample. If you are interested in training model using slices 151673-151675, please visit the link: https://github.com/cmzuo11/stClinic/wiki/Tutorial-1:-10X-Visium-(DLPFC-dataset). We have put the trained model on the link: https://github.com/cmzuo11/stClinic/blob/main/Datasets/DLPFC/adata_refer_151673_151675.h5ad. If you have interested in revisiting our transfer data, please check: https://github.com/cmzuo11/stClinic/blob/main/Datasets/DLPFC/adata_query.h5ad.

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

from pathlib import Path
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics import normalized_mutual_info_score as nmi_score
from sklearn.metrics import silhouette_score as s_score

import stClinic as stClinic

warnings.filterwarnings("ignore")
```
