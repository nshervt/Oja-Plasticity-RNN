import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from torch.nn import functional as F
from contextlib import contextmanager
from torch.nn.utils.rnn import pad_sequence


def compute_hvp(loss, model, vector):
    """
    Compute the Hessian-vector product (HVP) for the current loss.

    Parameters:
        loss (torch.Tensor): The scalar loss computed from your model.
        model (nn.Module): The model whose parameters we differentiate.
        vector (torch.Tensor): A vector (flattened) of the same dimension as all parameters.

    Returns:
        hv (torch.Tensor): The Hessian-vector product.
    """
    # First, compute gradient of loss w.r.t. parameters
    grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
    grad_vector = torch.cat([g.contiguous().view(-1) for g in grads])

    # Compute the dot product of the gradient with the vector.
    grad_dot_vector = torch.dot(grad_vector, vector)

    # Compute second derivative: gradient of the above dot product.
    hv = torch.autograd.grad(grad_dot_vector, model.parameters(), retain_graph=True)
    hv = torch.cat([h.contiguous().view(-1) for h in hv])

    return hv

def power_iteration(loss, model, num_iters=20):
    """
    Estimate the largest eigenvalue of the Hessian (curvature) via power iteration.

    Mathematical definition:
      - Let the Hessian be defined as H(θ) = ∇²L(θ), where L is the loss.
      - The top eigenvalue is defined as:
          λ_max = max_{||v||=1} v^T H(θ) v.

    Parameters:
        loss (torch.Tensor): The loss computed from your current mini-batch.
        model (nn.Module): The model with parameters θ.
        num_iters (int): Number of iterations for the power method.

    Returns:
        eigenvalue (float): The estimated largest eigenvalue.
        vector (torch.Tensor): The corresponding eigenvector (flattened).
    """
    # Flatten all model parameters into a single vector.
    param_vector = torch.cat([p.view(-1) for p in model.parameters()])

    # Initialize a random vector with the same size.
    vector = torch.randn_like(param_vector)
    vector = vector / (vector.norm() + 1e-6)

    eigenvalue = None
    for _ in range(num_iters):
        hv = compute_hvp(loss, model, vector)
        eigenvalue = torch.dot(vector, hv)  # Rayleigh quotient
        vector = hv / (hv.norm() + 1e-6)

    return eigenvalue.item(), vector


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
    con = 4 * eigvec[0] * eigvec[2] - eigvec[1]**2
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


def accuracy(logits, label):
    """
        Compute accuracy.

    The function computes the accuracy of the predicted logits compared to the
    ground truth labels.

    :param logits: (torch.Tensor) predicted logits,
    :param label: (torch.Tensor) ground truth labels,
    :return: accuracy of the predicted logits.
    """
    # -- obtain predicted class labels
    pred = F.softmax(logits, dim=1).argmax(dim=1)

    return torch.eq(pred, label).sum().item() / len(label)


def orthonormality_error(w, res_dir):
    """
    Measure the orthonormality error ||ww^T-I|| for the weight matrices of all layers.
    """
    orth_err = (torch.matmul(w, w.T) - torch.eye(w.shape[0], device=w.device)).norm()
    log([orth_err.cpu().detach().numpy()], f'{res_dir}/orth_err.txt')


def oja_error(h_t, w, res_dir):
    """
    Measure deviation from the stable solution of the Oja's rule.
    """
    # -- per layer error
    err = [((torch.matmul(h_pre, w.T) - torch.matmul(torch.matmul(h_post, w.T), w)).norm(dim=1) ** 2).mean()
         for h_pre, h_post in zip(h_t[:, :-1, :], h_t[:, 1:, :])]
    log([e.cpu().detach().numpy() for e in err], f'{res_dir}/oja_err.txt')

    # -- start to end error
    err = [((torch.matmul(h_t[:, 0, :], w.T) -
             torch.matmul(torch.matmul(h_t[:, -1, :], w.T), w)).norm(dim=1) ** 2).mean()]
    log([e.cpu().detach().numpy() for e in err], f'{res_dir}/oja_err_start2end.txt')


def stats(model, loss_func, sequence, target, res_dir, hidden_stats=False):
    with torch.no_grad():
        # -- predict
        prediction, hidden = model(sequence, return_hidden=True)

        # -- compute stats
        loss = loss_func(prediction, target)

        # -- compute accuracy
        acc = accuracy(prediction, target)

        # # -- calculate orthonormality error
        # orthonormality_error(model.rnn1.W, res_dir)
        #
        # # -- calculate Oja's error
        # oja_error(hidden, model.rnn1.W, res_dir)

        if hidden_stats:
            # -- compute norm of hidden states ||h_t||
            log(list(torch.norm(hidden, dim=2).mean(dim=0).cpu().numpy()),
                f'{res_dir}/hidden_norms_pre_activation.txt')

            # -- compute the L2 distance between hidden states and the final hidden state
            h_dist = hidden - hidden[:, -1, :].unsqueeze(1)
            log(list(torch.norm(h_dist, dim=2).mean(dim=0).cpu().numpy())[:-1],
                f'{res_dir}/hidden_dist_norms_pre_activation.txt')

            # -- compute norm of hidden states ||h_t||
            log(list(torch.norm(model.rnn1.g(hidden), dim=2).mean(dim=0).cpu().numpy()),
                f'{res_dir}/hidden_norms.txt')

            # -- compute the L2 distance between hidden states and the final hidden state
            h_dist = model.rnn1.g(hidden) - model.rnn1.g(hidden)[:, -1, :].unsqueeze(1)
            log(list(torch.norm(h_dist, dim=2).mean(dim=0).cpu().numpy())[:-1],
                f'{res_dir}/hidden_dist_norms.txt')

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
