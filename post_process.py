


res_dir = '/Users/nshervt/Private/Research/PostDoc/SpatialComp/Codes/seRNN/results/test_25'
test_name = '2024-02-27_16-03-41_9'  # '2024-02-22_11-09-25_18'
frame_coef = 150
hh_dim = 225
dt = 3500/(7*150)
# open .npy file 'hidden_state.npy'
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


def gkernel(l=3, sig=2):
    """\
    Gaussian Kernel Creator via given length and sigma
    """

    ax = np.linspace(-(l - 1) / 2., (l - 1) / 2., l)
    xx, yy = np.meshgrid(ax, ax)

    kernel = np.exp(-0.5 * (np.square(xx) + np.square(yy)) / np.square(sig))

    return kernel / np.sum(kernel)


def strideConv(arr, arr2, s):
    return signal.convolve2d(arr, arr2[::-1, ::-1], mode='valid')[::s, ::s]


filter = gkernel(int(np.sqrt(hh_dim) - 7), 2)


plt.figure()
plt.imshow(filter, interpolation='nearest', cmap='viridis')
plt.colorbar()
plt.savefig(f'{res_dir}/{test_name}/filter.pdf', bbox_inches='tight')
plt.show()
plt.close()
quit()


for i in range(8):
    hidden_state = np.load(f'{res_dir}/{test_name}/hidden_state_{i}.npy')

    plt.plot(hidden_state)
    plt.savefig(f'{res_dir}/{test_name}/sample_{i + 1}/hidden_state.png')
    plt.close()

    hidden_state_g = np.load(f'{res_dir}/{test_name}/hidden_state_g_{i}.npy')

    plt.plot(hidden_state_g)
    plt.savefig(f'{res_dir}/{test_name}/sample_{i + 1}/hidden_state_g.png')
    plt.close()

    for j in range(len(hidden_state)):

        firing_rate = hidden_state_g[j, :].reshape(int(np.sqrt(hh_dim)), int(np.sqrt(hh_dim)))

        # plt.imshow(firing_rate, interpolation='nearest', vmin=firing_rate.min(), vmax=firing_rate.max(), cmap='jet')
        # plt.colorbar()
        # plt.savefig(f'{res_dir}/{test_name}/sample_{i + 1}/hidden_state_2D_time_{j}.png')
        # plt.close()

        LFP = strideConv(firing_rate, filter, 1)

        plt.imshow(LFP, interpolation='nearest', vmin=-.45, vmax=.45, cmap='jet')
        plt.colorbar()

        k = j // frame_coef
        if k == 0:
            plt.title(f'Fixation period; {int(j * dt)} ms'.rjust(14))
        elif k == 1:
            plt.title(f'Sample period; {int(j * dt)} ms'.rjust(14))
        elif k >= 2 and k <= 5:
            plt.title(f'Delay period; {int(j * dt)} ms'.rjust(14))
        elif k == 6:
            plt.title(f'Test period; {int(j * dt)} ms'.rjust(14))

        plt.savefig(f'{res_dir}/{test_name}/sample_{i + 1}/LFP_array_time_g_{j}.png')
        plt.close()

        # firing_rate_g = hidden_state_g[j, :].reshape(14, 14)
        #
        # plt.imshow(firing_rate_g, interpolation='nearest', vmin=-1.1, vmax=1.1, cmap='jet')
        # plt.colorbar()
        # plt.savefig(f'{res_dir}/{test_name}/sample_{i + 1}/hidden_state_g_2D_time_{j}.png')
        # plt.close()


    #
    #
    # for j in range(len(hidden_state_g)):
    #     plt.imshow(hidden_state_g[j, :].reshape(8, 8), interpolation='nearest', vmin=-1., vmax=1., cmap='jet')
    #     plt.colorbar()
    #     plt.savefig(f'{res_dir}/sample_{i + 1}/hidden_state_g_2D_time_{j}.png')
    #     plt.close()
    #
    #     plt.imshow(hidden_state[j, :].reshape(8, 8), interpolation='nearest', vmin=-1., vmax=1., cmap='jet')
    #     plt.colorbar()
    #     plt.savefig(f'{res_dir}/sample_{i + 1}/LFP_array_g_time_{j}.png')
    #     plt.close()

