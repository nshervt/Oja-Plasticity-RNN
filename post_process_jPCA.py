import numpy as np
import jPCA
from jPCA.util import load_churchland_data, plot_projections
import matplotlib.pyplot as plt

fps = 300
res_dir = './results/test_2/2024-03-11_16-10-42_30'
t_delays = [1., 1.41, 2., 2.83, 4.]
for i in range(len(t_delays)):
    samples = []
    for delay in t_delays[i:]:

        # -- load task conditions  # fixme: get task conditions from dataset?
        data = np.load(f'{res_dir}/hidden_state_delay_{int(delay * 1000)}ms.npy')
        idx_start = int(np.ceil(fps * (1 + delay / 2)))
        idx_end = idx_start + int(np.ceil(fps * (t_delays[i] / 2)))

        for data_ in data:
            samples.append(data_[idx_start:idx_end, :])

    # -- create a jPCA object
    jpca = jPCA.JPCA(num_jpcs=6)

    t_start, t_end = 0, int(t_delays[i] / 2 * 1000)
    times = list(np.linspace(t_start, t_end, int(np.ceil(fps * (t_delays[i] / 2)))))
    (projected, full_data_var, pca_var_capt, jpca_var_capt) = jpca.fit(samples, times=times, tstart=t_start, tend=t_end)

    # -- plot the projections
    fig, axes = plt.subplots(1, 1, figsize=(5, 5))
    plot_projections(projected, x_idx=0, y_idx=1, colormap=plt.cm.inferno)
    # for trajectory in projected:
    #     plt.plot(trajectory[:, 0], trajectory[:, 1], color='r')

    # -- plot average trajectory
    average_traj = np.mean(np.stack(projected), axis=0)
    plt.plot(average_traj[:, 0], average_traj[:, 1], 'ob', linewidth=2)

    plt.title("jPCA Plane 1")
    plt.tight_layout()
    plt.savefig(f'{res_dir}/jPCA_delay_2_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
    plt.close()
