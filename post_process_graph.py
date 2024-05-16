import os
import bct
import torch
import numpy as np
import matplotlib.pyplot as plt

from utils import log

# -- set seed
np.random.seed(0)
torch.manual_seed(0)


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


def get_graph_properties(res_dir):
    # -- load reccurent connection
    hh_weight = np.load(f'{res_dir}/hh_weights.npy')
    hh_weight_ = np.where(abs(hh_weight) > np.quantile(hh_weight, q=0.9), 1, 0)

    # -- compute node degree
    degree = sorted(np.sum(hh_weight_, axis=0), reverse=True)

    # -- plot node degree
    plt.plot(degree)
    plt.title('Node Degree Distribution')
    plt.ylim(0, 160)
    plt.savefig(f'{res_dir}/degree.png', bbox_inches='tight')
    plt.close()

    # -- compute small-worldness and modularity
    smw = small_worldness(hh_weight_, hh_dim=225)
    _, mod = bct.modularity_und(hh_weight_, gamma=1)
    log([smw], f'{res_dir}/small_worldness.txt', mode='w')
    log([mod], f'{res_dir}/modularity.txt', mode='w')

    # -- plot the recurrent connection
    plt.imshow(hh_weight, cmap='hot', interpolation='nearest', vmin=-0.3, vmax=0.3)
    plt.title(f'small-worldness: {smw:.4f}\nmodularity: {mod:.4f}', fontsize=20, fontweight='bold')
    plt.colorbar()
    plt.savefig(f'{res_dir}/weight.png', bbox_inches='tight')
    plt.close()

    # -- plot the recurrent connection (binary)
    plt.imshow(hh_weight_, cmap='binary', interpolation='nearest')
    plt.title(f'small-worldness: {smw:.4f}\nmodularity: {mod:.4f}', fontsize=20, fontweight='bold')
    plt.colorbar()
    plt.savefig(f'{res_dir}/weight_binary.png', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    # -- get directories
    for test_name in ['test_9']:
        res_dirs = [f'./results/results_/{test_name}/{d}' for d in os.listdir(f'./results/results_/{test_name}/')
                        if os.path.isdir(f'./results/results_/{test_name}/{d}')]

        for res_dir in res_dirs:
            if True:
                print(res_dir)

                try:
                    # -- get graph properties
                    get_graph_properties(res_dir)
                except:
                    pass
