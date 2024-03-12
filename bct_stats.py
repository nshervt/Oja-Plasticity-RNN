# import torch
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


res_dirs = ['./results/se/2024-01-29_13-44-18_2',
            './results/vanilla/2024-01-29_13-41-59_32']


for res_dir in res_dirs:
    mod = []
    smw = []
    for i in range(20+1):
        # -- load hidden weights
        hh_weight = np.load(f'{res_dir}/hh_weights_{i}.npy')

        # -- turn the matrix into a binary matrix by thresholding it at the 90th percentile
        hh_weight_ = np.where(abs(hh_weight) > np.quantile(hh_weight, q=0.9), 1, 0)

        # -- compute the modularity of the network
        _, q_stat = bct.modularity_und(hh_weight_, gamma=1)
        smw_ = small_worldness(hh_weight_, hh_dim=len(hh_weight_))

        # -- store graph stats
        log([q_stat], f'{res_dir}/mod.txt')
        log([smw_], f'{res_dir}/_smw.txt')
