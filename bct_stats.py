# import torch
import os
import numpy as np
import matplotlib.pyplot as plt
import bct

from utils import log


def small_worldness(A, hh_dim=225):
    """

    This version of the function is implemented by
     https://doi.org/10.1038/s42256-023-00748-9
    :param A:
    :return:
    """
    # Empirical clustering and path length
    clu = np.mean(bct.clustering_coef_bu(A))
    pth = bct.efficiency_bin(A)
    # Run nperm null models
    nperm = 1000
    cluperm = np.zeros((nperm, 1))
    pthperm = np.zeros((nperm, 1))
    for perm in range(nperm):
        Wperm = np.random.rand(hh_dim, hh_dim)
        # Make it into a matrix
        Wperm = np.matrix(Wperm)
        # Make symmetrical
        Wperm = Wperm + Wperm.T
        Wperm = np.divide(Wperm, 2)
        # Binarise
        threshold, upper, lower = .7, 1, 0
        Aperm = np.where(Wperm > threshold, upper, lower)
        # Take null model
        cluperm[perm] = np.mean(bct.clustering_coef_bu(Aperm))
        pthperm[perm] = bct.efficiency_bin(Aperm)
    # Take the average of the nulls
    clunull = np.mean(cluperm)
    pthnull = np.mean(pthperm)
    # Compute the small worldness
    smw = np.divide(np.divide(clu, clunull), np.divide(pth, pthnull))

    return smw


res_dir = './results/test_1'
epochs = 5000

# -- get all folders in res_dir
res_dirs = [f'{res_dir}/{f}' for f in os.listdir(res_dir) if os.path.isdir(f'{res_dir}/{f}')]
res_dirs.sort()

# -- compute modularity and small-worldness for each test
for res_dir in [res_dirs]:
    mod, smw = [], []
    for i in range(9, epochs, 100):
        print(i+1)

        # -- load hidden weights
        hh_weight = np.load(f'{res_dir}/hh_weights_{i+1:05}.npy')

        # -- turn the matrix into a binary matrix by thresholding it at the 90th percentile
        hh_weight_ = np.where(abs(hh_weight) > np.quantile(hh_weight, q=0.9), 1, 0)

        # -- compute the modularity and small-worldness of the network
        _, mod_ = bct.modularity_und(hh_weight_, gamma=1)
        smw_ = small_worldness(hh_weight_, hh_dim=len(hh_weight_))

        # -- store graph stats
        log([mod_], f'{res_dir}/_mod.txt')
        log([smw_], f'{res_dir}/_smw.txt')

        mod.append(mod_)
        smw.append(smw_)

    # -- plot the stats
    plt.plot(mod, label='Modularity')
    plt.savefig(f'{res_dir}/modularity.png', bbox_inches='tight')
    plt.close()

    plt.plot(smw, label='Small-worldness')
    plt.savefig(f'{res_dir}/small_worldness.png', bbox_inches='tight')
    plt.close()

