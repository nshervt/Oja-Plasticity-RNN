import os
import jPCA
import numpy as np
import matplotlib.pyplot as plt

from jPCA.util import plot_projections


def pre_proces_tamal():

    # -- params
    fps = 300
    n_session = 12
    res_dir = './results/test_11/2024-03-19_06-33-30_22'  # test_2/2024-03-11_16-10-42_30'

    # -- load data
    data = np.load(f'{res_dir}/trial_avgs_15.npy', allow_pickle=True).item()

    t_delays = [1., 1.41, 2., 2.83, 4.]
    samples_ = []
    project_ = []
    for i in range(len(t_delays)):
        samples = []

        # data = {i: [...] for i in range(n_session)}
        idx_start = fps + int(t_delays[i] * fps) // 2
        duration = int(np.ceil(int(t_delays[i] * fps) / 2))
        idx_end = idx_start + duration
        print(f'start {idx_start}, end {idx_end}, len {duration}')

        for data_ in data.values():
            samples.append(data_[i][idx_start:idx_end])

        # -- create a jPCA object
        jpca = jPCA.JPCA(num_jpcs=6)

        t_start, t_end = 0, duration
        times = list(np.linspace(t_start, t_end, duration))
        (projected, full_data_var, pca_var_capt, jpca_var_capt) = jpca.fit(samples, times=times, tstart=t_start, tend=t_end)
        print(len(projected))
        print(projected[0].shape)

        samples_.append(samples)
        project_.append(projected)
        # quit()

        # -- plot the projections
        # fig, axes = plt.subplots(1, 1, figsize=(5, 5))
        # plot_projections(projected, x_idx=0, y_idx=1, colormap=plt.cm.inferno)
        for trajectory in projected:
            plt.plot(trajectory[:, 0], trajectory[:, 1], color='r')
            plt.plot(trajectory[0, 0], trajectory[0, 1], 'ob', markersize=5)

        # -- plot average trajectory
        average_traj = np.mean(np.stack(projected), axis=0)
        plt.plot(average_traj[:, 0], average_traj[:, 1], 'ob', linewidth=2)

        plt.title("jPCA Plane 1")
        plt.tight_layout()
        plt.savefig(f'{res_dir}/jPCA_delay_2_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
        plt.close()


def pre_proces_no_trial_avg(res_dir):
    # -- params
    fps = 300
    t_delays = [1., 1.41, 2., 2.83, 4.]
    # res_dir = './results/test_11/2024-03-19_06-31-24_8'  # test_2/2024-03-11_16-10-42_30'

    # -- load data
    data = np.load(f'{res_dir}/task_conditions.npy', allow_pickle=True).item()
    data_keys = list(data.keys())

    for i in range(len(t_delays)):

        idx_start = fps + int(t_delays[i] * fps) // 2
        duration = int(np.ceil(int(t_delays[i] * fps) / 2))
        idx_end = idx_start + duration
        print(f'start {idx_start}, end {idx_end}, len {duration}')

        samples = []
        for trial in data[data_keys[i]]:
            samples.append(trial[idx_start:idx_end])

        # -- create a jPCA object
        jpca = jPCA.JPCA(num_jpcs=6)

        t_start, t_end = 0, duration
        times = list(np.linspace(t_start, t_end, duration))
        (projected, full_data_var, pca_var_capt, jpca_var_capt) = jpca.fit(samples, times=times, tstart=t_start,
                                                                           tend=t_end)
        # -- plot the projections
        # fig, axes = plt.subplots(1, 1, figsize=(5, 5))
        # plot_projections(projected, x_idx=0, y_idx=1, colormap=plt.cm.inferno)
        for trajectory in projected:
            plt.plot(trajectory[:, 0], trajectory[:, 1], color='r')
            plt.plot(trajectory[0, 0], trajectory[0, 1], 'ob', markersize=5)

        # -- plot average trajectory
        average_traj = np.mean(np.stack(projected), axis=0)
        plt.plot(average_traj[:, 0], average_traj[:, 1], 'ob', linewidth=2)

        plt.title("jPCA Plane 1")
        plt.tight_layout()
        plt.savefig(f'{res_dir}/jPCA_delay_2_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
        plt.close()


# get all directories in results './results/test_11/'
for test_name in ['test_12']:
    res_dirs = [f'./results/{test_name}/{d}' for d in os.listdir(f'./results/{test_name}/')
                if os.path.isdir(f'./results/{test_name}/{d}')]

    for res_dir in res_dirs:
        try:
            pre_proces_no_trial_avg(res_dir)
        except:
            pass