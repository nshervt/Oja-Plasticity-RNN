import os
import numpy as np
import matplotlib.pyplot as plt

from jPCA.util import preprocess

from utils import read_args_file


def plot_PETH(res_dir, data, args):

    # -- params
    t_delays = [1., 1.41, 2., 2.83, 4.]
    data_keys = list(data.keys())
    fps = int(args['fps'])

    # -- plot PETHs
    for i in range(len(t_delays)):

        # -- get indices for sample, distractor, and test onset
        idx_dstr_st = fps + int(t_delays[i] * fps) // 2
        idx_test_st = idx_dstr_st + int(np.ceil(int(t_delays[i] * fps) / 2))
        idx_smpl_st = fps // 2
        idx_smpl_ed = fps
        idx_dstr_ed = idx_dstr_st + int(0.25 * fps)
        times = list(np.round(np.linspace(0, (1.5 + t_delays[i]) * 1000, num=len(data[data_keys[i]][0])), 1))

        # -- preprocess hidden states
        data_list, _, _ = preprocess(data[data_keys[i]], times=times, tstart=times[0], tend=times[-1],
                                     soft_normalize=0.5, subtract_cc_mean=False, pca=False)

        # -- sort PETHs by the peak firing rate
        mean_PETH = np.mean(np.stack(data_list), axis=0)

        # -- sort sample induced PETHs by the peak firing rate
        mean_PETH_dstr = np.mean(np.stack([data[idx_smpl_st:idx_dstr_st] for data in data_list]), axis=0)
        idx_peak_dstr = np.argmax(mean_PETH_dstr, axis=0)
        times_peak_dstr = np.array(times[idx_smpl_st:idx_dstr_st])[idx_peak_dstr]

        # -- sort distractor induced PETHs by the peak firing rate
        mean_PETH_smpl = np.mean(np.stack([data[idx_dstr_st:idx_test_st] for data in data_list]), axis=0)
        idx_peak_smpl = np.argmax(mean_PETH_smpl, axis=0)
        times_peak_smpl = np.array(times[idx_dstr_st:idx_test_st])[idx_peak_smpl]

        """ 
            plot scatter plot of peak firing rate 
        """
        plot_height = 5
        aspect_ratio = 0.98 * mean_PETH_dstr.shape[0] / mean_PETH_dstr.shape[1]
        plot_width = plot_height * aspect_ratio
        plt.figure(figsize=(plot_width, plot_height))

        for j, neuron_idx in enumerate(np.argsort(times_peak_dstr)):
            plt.scatter(times_peak_dstr[neuron_idx], j, color='blue', marker='o')
        for j, neuron_idx in enumerate(np.argsort(times_peak_smpl)):
            plt.scatter(times_peak_smpl[neuron_idx], j, color='red', marker='o')

        plt.title(f"Peak Firing Rate {int(t_delays[i] / 2 * 1000)}ms")
        plt.xlabel("Time (ms)")
        plt.ylabel("Sorted Neurons")
        plt.gca().invert_yaxis()
        plt.grid(True)
        plt.axvline(times[idx_smpl_st], color='blue', linestyle='--', alpha=0.4, label='Sample onset')
        plt.axvline(times[idx_smpl_ed], color='blue', linestyle='--', alpha=0.4, label='Sample end')
        plt.axvline(times[idx_dstr_st], color='purple', linestyle='--', alpha=0.4, label='Distractor onset')
        plt.axvline(times[idx_dstr_ed], color='purple', linestyle='--', alpha=0.4, label='Distractor end')
        plt.axvspan(times[idx_smpl_st], times[idx_dstr_st], color='blue', alpha=0.2, label='Sample induced')
        plt.axvspan(times[idx_dstr_st], times[idx_test_st], color='purple', alpha=0.2, label='Distractor induced')
        plt.savefig(f'{res_dir}/peak_firing_rate_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
        plt.close()

        """ 
            plot average PETH for distractor 
        """
        length_ = 375
        aspect_ratio = 14 * length_ / mean_PETH_dstr.shape[1]
        plt.imshow(mean_PETH_dstr[:, np.argsort(idx_peak_dstr)].T,
                   extent=[times[idx_smpl_st], times[idx_dstr_st], 0, mean_PETH_dstr.shape[1]],
                   aspect=aspect_ratio)
        plt.title(f"Average PETH {int(t_delays[i] / 2 * 1000)}ms")
        plt.xlabel("Time (ms)")
        plt.ylabel("Neuron")
        plt.savefig(f'{res_dir}/PETH_avg_smpl_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
        plt.close()

        """ 
            plot average PETH for sample 
        """
        plt.imshow(mean_PETH_smpl[:, np.argsort(idx_peak_smpl)].T,
                   extent=[times[idx_dstr_st], times[idx_test_st], 0, mean_PETH_smpl.shape[1]],
                   aspect=aspect_ratio)
        plt.title(f"Average PETH {int(t_delays[i] / 2 * 1000)}ms")
        plt.xlabel("Time (ms)")
        plt.ylabel("Neuron")
        plt.savefig(f'{res_dir}/PETH_avg_dstr_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
        plt.close()

        """ 
            plot trial-averaged activation
        """
        plot_height = 5
        aspect_ratio = 0.28 * mean_PETH_dstr.shape[0] / mean_PETH_dstr.shape[1]
        plot_width = plot_height * aspect_ratio
        plt.figure(figsize=(plot_width, plot_height))
        plt.plot(times, mean_PETH, lw=1.)
        plt.ylim([-0.8, 0.8])
        plt.xlim([times[0], times[-1]])
        plt.title(f"Average PETH evolution\n({int(t_delays[i] / 2 * 1000)}ms)", fontsize=10)
        plt.xlabel("Time (ms)", fontsize=10)
        plt.ylabel("Activation", fontsize=10)
        plt.xticks(fontsize=6)
        plt.yticks(fontsize=6)
        plt.savefig(f'{res_dir}/PETH_avg_lineplot_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
        plt.close()

        """ 
            plot trial-averaged activation time derivative
        """
        plt.figure(figsize=(plot_width, plot_height))
        plt.plot(times[1:], (mean_PETH[1:] - mean_PETH[:-1]), lw=1.)
        plt.ylim([-0.03, 0.03])
        plt.xlim([times[0], times[-1]])
        plt.title(f"Time derivative\n of the average PETH evolution\n({int(t_delays[i] / 2 * 1000)}ms)", fontsize=10)
        plt.xlabel("Time (ms)", fontsize=10)
        plt.ylabel("Gradient", fontsize=10)
        plt.xticks(fontsize=6)
        plt.yticks(fontsize=6)
        plt.savefig(f'{res_dir}/PETH_grad_avg_lineplot_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
        plt.close()


if __name__ == '__main__':
    # -- get directories
    for test_name in ['test_9']:
        res_dirs = [f'./results/results_/{test_name}/{d}' for d in os.listdir(f'./results/results_/{test_name}/')
                        if os.path.isdir(f'./results/results_/{test_name}/{d}')]

        for res_dir in res_dirs:
            if True:

                print(res_dir)

                # -- load args
                args = read_args_file(f'{res_dir}/args.txt')

                try:
                    # -- load data
                    data = np.load(f'{res_dir}/task_conditions.npy', allow_pickle=True).item()

                    # -- get population activity histograms
                    plot_PETH(res_dir, data, args)
                except:
                    pass
