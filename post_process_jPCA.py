import os
import jPCA
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable
from utils import read_args_file, log, fit_ellipse, cart_to_pol


def calc_jpca_velocities(jpca_data, dt):

    # -- compute velocities on jPCA plane 1
    velocity = (jpca_data[:, 1:] - jpca_data[:, :-1]) / dt
    velocity = np.sqrt(velocity[:, :, 0] ** 2 + velocity[:, :, 1] ** 2)

    # -- compute angles from jPCA data
    angles = np.arctan2(jpca_data[:, :, 1], jpca_data[:, :, 0])

    # -- compute angular velocities
    angular_velocity = np.diff(angles) / dt

    return velocity, angular_velocity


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

        for j, (idx_start, idx_end, rot_inducer) in enumerate([(idx_dstr_st, idx_test_st, 'dstr'),
                                                               (idx_smpl_st, idx_dstr_st, 'smpl')]):

            # -- jPCA projection
            (projected, _, _, _) = jpca.fit(data[data_keys[i]], times=times, tstart=times[idx_start],
                                            tend=times[idx_end], soft_normalize=0.5, subtract_cc_mean=False,
                                            align_axes_to_data=False)

            # -- calculate velocities
            velocity, angular_velocity = calc_jpca_velocities(np.stack(projected)[:, :, :2], dt=1./int(args['fps']))
            velocity_norm = (velocity - velocity.min()) / (velocity.max() - velocity.min())

            # -- plot jPCA projections
            figure, ax = plt.subplots(1, 1, figsize=(5, 5))
            norm = Normalize(vmin=0, vmax=1)
            for k, trajectory in enumerate(projected):

                # -- create LineCollection
                points = trajectory[:, :2]
                segments = [points[i:i + 2] for i in range(len(points) - 1)]
                lc = LineCollection(segments, cmap='hot', norm=norm)
                lc.set_array(velocity_norm[k])
                ax.add_collection(lc)

                # -- plot the start point
                ax.plot(trajectory[0, 0], trajectory[0, 1], 'ob', markersize=5)

            # -- plot the average trajectory
            average_traj = np.mean(np.stack(projected), axis=0)
            ax.plot(average_traj[:, 0], average_traj[:, 1], color='b', linewidth=2)

            # -- add colorbar
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=.3)
            plt.colorbar(lc, cax=cax, norm=norm)

            # -- fit ellipse
            if i == 0 and j == 1:
                coeff = fit_ellipse(average_traj[:, 0], average_traj[:, 1])
                x0, y0, ap, bp, e, phi = cart_to_pol(coeff)
                log([e], f'{res_dir}/eccentricity.txt', mode='w')

                ax.set_title(f'eccentricity: {e:.4f}', fontsize=17, fontweight='bold')
            else:
                ax.set_title("jPCA Plane 1")
            ax.set_xlabel("jPC 1")
            ax.set_ylabel("jPC 2")

            # -- set xlim and ylim based on rot_inducer
            ax.set_aspect('equal', adjustable='box')
            scale = 3 if rot_inducer == 'smpl' else 1
            ax.set_xlim(-1.4 * scale, 1.4 * scale)
            ax.set_ylim(-1.4 * scale, 1.4 * scale)

            # -- save figure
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
