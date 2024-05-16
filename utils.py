import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from torch.nn import functional as F
from contextlib import contextmanager
from torch.nn.utils.rnn import pad_sequence


def fit_ellipse(x, y):
    """
    # from https://scipython.com/blog/direct-linear-least-squares-fitting-of-an-ellipse/

    Fit the coefficients a,b,c,d,e,f, representing an ellipse described by
    the formula F(x,y) = ax^2 + bxy + cy^2 + dx + ey + f = 0 to the provided
    arrays of data points x=[x1, x2, ..., xn] and y=[y1, y2, ..., yn].

    Based on the algorithm of Halir and Flusser, "Numerically stable direct
    least squares fitting of ellipses'.


    """

    D1 = np.vstack([x**2, x*y, y**2]).T
    D2 = np.vstack([x, y, np.ones(len(x))]).T
    S1 = D1.T @ D1
    S2 = D1.T @ D2
    S3 = D2.T @ D2
    T = -np.linalg.inv(S3) @ S2.T
    M = S1 + S2 @ T
    C = np.array(((0, 0, 2), (0, -1, 0), (2, 0, 0)), dtype=float)
    M = np.linalg.inv(C) @ M
    eigval, eigvec = np.linalg.eig(M)
    con = 4 * eigvec[0]* eigvec[2] - eigvec[1]**2
    ak = eigvec[:, np.nonzero(con > 0)[0]]
    return np.concatenate((ak, T @ ak)).ravel()


def cart_to_pol(coeffs):
    """
    # from https://scipython.com/blog/direct-linear-least-squares-fitting-of-an-ellipse/

    Convert the cartesian conic coefficients, (a, b, c, d, e, f), to the
    ellipse parameters, where F(x, y) = ax^2 + bxy + cy^2 + dx + ey + f = 0.
    The returned parameters are x0, y0, ap, bp, e, phi, where (x0, y0) is the
    ellipse centre; (ap, bp) are the semi-major and semi-minor axes,
    respectively; e is the eccentricity; and phi is the rotation of the semi-
    major axis from the x-axis.

    """

    # We use the formulas from https://mathworld.wolfram.com/Ellipse.html
    # which assumes a cartesian form ax^2 + 2bxy + cy^2 + 2dx + 2fy + g = 0.
    # Therefore, rename and scale b, d and f appropriately.
    a = coeffs[0]
    b = coeffs[1] / 2
    c = coeffs[2]
    d = coeffs[3] / 2
    f = coeffs[4] / 2
    g = coeffs[5]

    den = b**2 - a*c
    if den > 0:
        raise ValueError('coeffs do not represent an ellipse: b^2 - 4ac must'
                         ' be negative!')

    # The location of the ellipse centre.
    x0, y0 = (c*d - b*f) / den, (a*f - b*d) / den

    num = 2 * (a*f**2 + c*d**2 + g*b**2 - 2*b*d*f - a*c*g)
    fac = np.sqrt((a - c)**2 + 4*b**2)
    # The semi-major and semi-minor axis lengths (these are not sorted).
    ap = np.sqrt(num / den / (fac - a - c))
    bp = np.sqrt(num / den / (-fac - a - c))

    # Sort the semi-major and semi-minor axis lengths but keep track of
    # the original relative magnitudes of width and height.
    width_gt_height = True
    if ap < bp:
        width_gt_height = False
        ap, bp = bp, ap

    # The eccentricity.
    r = (bp/ap)**2
    if r > 1:
        r = 1/r
    e = np.sqrt(1 - r)

    # The angle of anticlockwise rotation of the major-axis from x-axis.
    if b == 0:
        phi = 0 if a < c else np.pi/2
    else:
        phi = np.arctan((2.*b) / (a - c)) / 2
        if a > c:
            phi += np.pi/2
    if not width_gt_height:
        # Ensure that phi is the angle to rotate to the semi-major axis.
        phi += np.pi/2
    phi = phi % np.pi

    return x0, y0, ap, bp, e, phi


def read_args_file(file_path):
    args = {}
    with open(file_path, 'r') as file:
        for line in file:
            key, value = line.strip().split(' : ')
            args[key.strip()] = value.strip()

    # -- set fps for older tests
    try:
        args['fps']
    except KeyError:
        args['fps'] = 2 * int(args['frame_coef'])

    return args


def adjacency_matrix_to_tensor(G):
    """
    Convert the adjacency matrix of a graph to a PyTorch tensor.

    Parameters:
        G (nx.Graph): The graph.

    Returns:
        torch.Tensor: The adjacency matrix tensor.
    """
    adjacency_matrix = nx.adjacency_matrix(G).todense()

    return torch.tensor(adjacency_matrix)


def my_collate_fn(batch):

    # -- sort batch based on input sequence length
    trials, targets = [list(i) for i in zip(*batch)]
    sorted_idx, sorted_trials = zip(*sorted(enumerate(trials), key=lambda x: x[1].size(0), reverse=True))

    # -- fet lengths of each trial
    input_lengths = [x.size(0) for x in list(sorted_trials)]  # todo: why do we need this? perhaps for loss?

    # -- pad trials and targets to the maximum length
    sorted_trials = pad_sequence(list(sorted_trials), batch_first=True)
    sorted_targets = pad_sequence([targets[idx] for idx in sorted_idx], batch_first=True)

    return sorted_trials, sorted_targets, input_lengths


def log(data, filename, mode='a'):
    with open(filename, mode) as f:
        np.savetxt(f, np.array(data), newline=' ', fmt='%0.6f')
        f.writelines('\n')


def get_quadrant(coord):
    x, y = coord[:, 0], coord[:, 1]
    conditions = [
        (np.abs(x) > 1) | (np.abs(y) > 1),
        (x >= 0) & (y >= 0),
        (x < 0) & (y >= 0),
        (x < 0) & (y < 0)
    ]
    choices = [5, 1, 2, 3]

    return np.select(conditions, choices, default=4)


def accuracy(pred, target, lengths, res_dir, file_name):

    # -- get final saccade coordinates
    pred = pred[torch.arange(len(lengths)), lengths - 1, :].cpu()
    target = target[torch.arange(len(lengths)), lengths - 1, :].cpu()

    # -- compute accuracy
    pred_quad, target_quad = get_quadrant(pred), get_quadrant(target)
    acc = np.equal(pred_quad, target_quad).sum().item() / len(pred)

    if file_name is not None:
        # -- plot correct saccades
        correct_indices = np.where(pred_quad == target_quad)[0]
        plt.plot(pred[correct_indices, 0], pred[correct_indices, 1], 'go')

        # -- plot incorrect saccades
        incorrect_indices = np.where(pred_quad != target_quad)[0]
        plt.plot(pred[incorrect_indices, 0], pred[incorrect_indices, 1], 'rx')

        # -- plot settings
        plt.plot(target[:, 0], target[:, 1], 'k^')
        plt.axhline(y=0, color='lightgray', linestyle='--')
        plt.axvline(x=0, color='lightgray', linestyle='--')
        plt.title(f'Accuracy: {acc:.2f}')
        plt.gca().set_aspect('equal')
        plt.xlim([-1, 1])
        plt.ylim([-1, 1])

        # -- store plot
        plt.savefig(f'{res_dir}/{file_name}', bbox_inches='tight')
        plt.close()

    return acc


def stats(model, loss_func, trial, target, lengths, res_dir, periods, epoch=0):
    with torch.no_grad():
        # -- predict
        decision = model(trial)

        # -- compute stats
        loss = loss_func(decision, target, lengths, model.rnn.W.weight, periods)
        acc = accuracy(decision, target, torch.tensor(lengths), res_dir, f'pred_{epoch:05}')

    return loss.item(), acc


@contextmanager
def my_profiler(function_name='.', quit_code=True):
    """
        Context manager for profiling the meta-learning model.

    This function is used to profile the meta-learning model. It uses the
    `torch.autograd.profiler.profile` function to profile the model and
    prints the results to the console.

    :
    """
    # -- print profiling header
    print(f'\nProfiling {function_name} . . .\n')

    # -- start profiling
    with torch.autograd.profiler.profile(record_shapes=True, profile_memory=True, use_cuda=True) as prof:
        # -- yield to the caller and run the wrapped code
        yield

    # -- print profiling results
    total_memory = prof.total_average()
    print(prof.key_averages().table(sort_by="cpu_memory_usage", row_limit=20))
    print(total_memory)

    # -- quit if quit_code is True
    if quit_code:
        quit()
    else:
        print(f'\nFinished profiling {function_name} . . . . . . . . . . . . . .')
