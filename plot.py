import os

import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D


mpl.rcParams['pdf.fonttype'] = 42

np.random.seed(3)


class Plot:
    def __init__(self, res_dir):
        self.res_dir = res_dir

    def __call__(self, res, fig_name, label, ylabel, ylim, save=True):
        # -- plot accuracy
        plt.plot(range(len(res)), res, label=label)

        # -- plot setting
        plt.xlabel('Epoch')
        plt.ylabel(ylabel)
        #
        # plt.xlim(xlim)
        plt.ylim(ylim)
        # plt.legend(loc=legend_loc, ncol=int(np.ceil(res.shape[2] / 5)), framealpha=0.3)

        sns.despine()
        plt.tight_layout()
        if label is not None:
            plt.legend()
        if save:
            plt.savefig(f'./results/{fig_name}', bbox_inches='tight')
            plt.close()


def main():

    plot = Plot(res_dir='./results')

    paths = ['se/2024-01-29_13-44-18_2', 'vanilla/2024-01-29_13-41-59_32']

    # -- plot setting
    sns.set(context='paper', style='white', font_scale=1.85, rc={"lines.linewidth": 2.0})
    sns.set_palette('muted')

    # -- plot
    ylabel = {'acc': 'Accuracy', 'loss': 'Loss', 'mod': 'Modularity', 'smw': 'Small-worldness'}
    ylim = {'acc': [0, 1], 'loss': [0, 2.5], 'mod': None, 'smw': None}
    for path in paths:
        for key in ['acc', 'loss']:
            plt.subplots(figsize=(16.7, 4.37))
            plt.subplot(1, 2, 1)

            res = np.nan_to_num(np.loadtxt(os.path.join('./results', path, f'{key}.txt')))

            # -- plot
            plot(res=res, fig_name=f'{path}/{key}', label=None, ylabel=ylabel[key], ylim=ylim[key])

    label = {'se': 'SE RNN', 'vanilla': 'Vanilla RNN'}
    for key in ['mod', 'smw']:
        plt.subplots(figsize=(16.7, 4.37))
        plt.subplot(1, 2, 1)

        for path in paths:
            res = np.nan_to_num(np.loadtxt(os.path.join('./results', path, f'{key}.txt')))

            # -- plot
            plot(res=res, fig_name=f'{key}', label=label[path.split('/')[0]], ylabel=ylabel[key], ylim=ylim[key], save='vanilla' in path)

    for path in paths:
        for i in [0, 20]:
            hh_weight = np.load(os.path.join('./results', path, f'hh_weights_{i}.npy'))

            plt.imshow(abs(hh_weight), vmin=0., vmax=0.4, cmap='viridis')
            plt.colorbar()

            sns.despine()
            plt.tight_layout()

            plt.savefig(f'./results/{path}/hh_weights_{i}', bbox_inches='tight')
            plt.close()

            # -- 3D visualization of recurrent connections
            grid_dims = (5, 5, 4)
            grid = np.array(np.meshgrid(*[np.arange(grid_dims[i], dtype=float) for i in range(3)])).T.reshape(-1, 3)

            fig = plt.figure()
            ax = Axes3D(fig)

            for i, v_i in enumerate(grid):
                for j, v_j in enumerate(grid):
                    weight = abs(hh_weight[i, j])
                    ax.plot([v_i[0], v_j[0]], [v_i[1], v_j[1]], [v_i[2], v_j[2]], color='k', linewidth=weight)

            ax.scatter(grid[:, 0], grid[:, 1], grid[:, 2], c='b', marker='.')

            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_zlabel('z')

            sns.despine()
            plt.tight_layout()

            plt.savefig(f'./results/{path}/3D_hh_weights_{i}', bbox_inches='tight')
            plt.close()


if __name__ == '__main__':
    main()
