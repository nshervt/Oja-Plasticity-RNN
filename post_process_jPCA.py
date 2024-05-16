import os
import jPCA
import numpy as np
import matplotlib.pyplot as plt

from jPCA.util import plot_projections

from utils import read_args_file, log, fit_ellipse, cart_to_pol


def get_rotational_dynamics(res_dir, data, args):
    # -- params
    t_delays = [1., 1.41, 2., 2.83, 4.]
    data_keys = list(data.keys())
    fps = int(args['fps'])

    # -- initialize jPCA
    jpca = jPCA.JPCA(num_jpcs=6)

    for i in range(len(t_delays)):

        # -- get indices for sample, distractor, and test onset
        idx_dstr_st = fps + int(t_delays[i] * fps) // 2
        idx_test_st = idx_dstr_st + int(np.ceil(int(t_delays[i] * fps) / 2))
        idx_smpl_st = fps // 2
        times = list(np.round(np.linspace(0, (1.5 + t_delays[i]) * 1000, num=len(data[data_keys[i]][0])), 1))

        for j, (idx_start, idx_end, rot_inducer, plot_lim) in enumerate([(idx_dstr_st, idx_test_st, 'dstr', 1.4),
                                                                         (idx_smpl_st, idx_dstr_st, 'smpl', 4.2)]):

            # -- jPCA projection
            (projected, _, _, _) = jpca.fit(data[data_keys[i]], times=times, tstart=times[idx_start],
                                            tend=times[idx_end], soft_normalize=0.5, subtract_cc_mean=False,
                                            align_axes_to_data=False)

            # -- plot jPCA projections
            figure, ax = plt.subplots(1, 1, figsize=(5, 5))

            # -- set limits and aspect ratio
            common_limits = [-plot_lim, plot_lim]
            ax.set_xlim(common_limits)
            ax.set_ylim(common_limits)
            ax.set_aspect('equal', adjustable='box')

            # -- average trajectory
            average_traj = np.mean(np.stack(projected), axis=0)

            # -- fit ellipse
            if i == 0 and j == 1:
                coeff = fit_ellipse(average_traj[:, 0], average_traj[:, 1])
                x0, y0, ap, bp, e, phi = cart_to_pol(coeff)

            for trajectory in projected:
                ax.plot(trajectory[:, 0], trajectory[:, 1], color='r')
                ax.plot(trajectory[0, 0], trajectory[0, 1], 'ob', markersize=5)
            ax.plot(average_traj[:, 0], average_traj[:, 1], color='b', linewidth=2)

            # -- fit ellipse
            if i == 0 and j == 1:
                plt.title(f'eccentricity: {e:.4f}', fontsize=20, fontweight='bold')
                log([e], f'{res_dir}/eccentricity.txt', mode='w')
            else:
                ax.set_title("jPCA Plane 1")
            ax.set_xlabel("jPC 1")
            ax.set_ylabel("jPC 2")

            figure.tight_layout()
            figure.savefig(f'{res_dir}/jPCA_{rot_inducer}_{int(t_delays[i] / 2 * 1000)}ms.png', bbox_inches='tight')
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

                    # -- get rotational dynamics
                    get_rotational_dynamics(res_dir, data, args)
                except:
                    pass
