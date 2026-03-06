import torch
import numpy as np
import networkx as nx

from torch.nn import functional as F
from contextlib import contextmanager
from torch.nn.utils.rnn import pad_sequence


def compute_hvp(loss, model, vector):
    """
        Compute Hessian-vector product.

    :param loss: (torch.Tensor) Scalar loss with gradient tracking enabled.
    :param model: (nn.Module) Model used to compute the loss.
    :param vector: (torch.Tensor) Flat vector in model parameter order.
    :return: torch.Tensor: Hessian-vector product in the same order.
    """
    # -- compute gradient of loss w.r.t. parameters
    grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
    grad_vector = torch.cat([g.contiguous().view(-1) for g in grads])

    # -- compute the dot product of the gradient with the vector.
    grad_dot_vector = torch.dot(grad_vector, vector)

    # -- compute second derivative: gradient of the above dot product.
    hv = torch.autograd.grad(grad_dot_vector, model.parameters(), retain_graph=True)
    hv = torch.cat([h.contiguous().view(-1) for h in hv])

    return hv


def power_iteration(loss, model, num_iters=20):
    """
        Estimate dominant Hessian eigenpair.

    :param loss: (torch.Tensor) Scalar loss with gradient tracking enabled.
    :param model: (nn.Module) Model used to compute the loss.
    :param num_iters: (int) Number of power iterations. Must be positive.
    :return: tuple: Estimated eigenvalue of largest magnitude (float) and
        its flattened eigenvector (torch.Tensor).
    """
    # -- flatten all model parameters into a single vector.
    param_vector = torch.cat([p.view(-1) for p in model.parameters()])

    # -- initialize a random vector with the same size.
    vector = torch.randn_like(param_vector)
    vector = vector / (vector.norm() + 1e-6)

    eigenvalue = None
    for _ in range(num_iters):
        hv = compute_hvp(loss, model, vector)
        eigenvalue = torch.dot(vector, hv)  # Rayleigh quotient
        vector = hv / (hv.norm() + 1e-6)

    return eigenvalue.item(), vector


def read_args_file(file_path):
    """
        Read saved arguments.

    :param file_path: (str) Path to the experiment's args.txt file.
    :return: dict: Argument names and values as strings.
    """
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
        Build adjacency tensor.

    :param G: (nx.Graph) Input graph.
    :return: torch.Tensor: Dense adjacency matrix in the graph's node order.
    """
    adjacency_matrix = nx.adjacency_matrix(G).todense()

    return torch.tensor(adjacency_matrix)


def log(data, filename, mode='a'):
    """
        Log numeric values.

    :param data: (array-like) Values to write on one line.
    :param filename: (str) Path to the log file.
    :param mode: (str) File mode. Defaults to append ('a').
    """
    with open(filename, mode) as f:
        np.savetxt(f, np.array(data), newline=' ', fmt='%0.6f')
        f.writelines('\n')


def accuracy(logits, label):
    """
        Compute classification accuracy.

    :param logits: (torch.Tensor) Class scores of shape (batch, classes).
    :param label: (torch.Tensor) Target class indices of shape (batch,).
    :return: float: Fraction of correctly classified samples.
    """
    # -- obtain predicted class labels
    pred = F.softmax(logits, dim=1).argmax(dim=1)

    return torch.eq(pred, label).sum().item() / len(label)


def orthonormality_error(w, res_dir):
    """
        Log row orthonormality error.

    Append the Frobenius norm of w @ w.T - I to orth_err.txt.

    :param w: (torch.Tensor) Weight matrix whose rows are compared.
    :param res_dir: (str) Directory for the error log.
    """
    orth_err = (torch.matmul(w, w.T) - torch.eye(w.shape[0], device=w.device)).norm()
    log([orth_err.cpu().detach().numpy()], f'{res_dir}/orth_err.txt')


def oja_error(h_t, w, res_dir):
    """
        Log Oja errors.

    Average the squared residual over consecutive time steps in each
    sequence. For the first and last states, average across the batch.

    :param h_t: (torch.Tensor) Hidden states of shape
        (batch, time, hidden_size).
    :param w: (torch.Tensor) Recurrent weight matrix.
    :param res_dir: (str) Directory for oja_err.txt and oja_err_start2end.txt.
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
    """
        Compute loss and accuracy.

    :param model: (nn.Module) Recurrent model to evaluate.
    :param loss_func: (callable) Loss function.
    :param sequence: (torch.Tensor) Inputs of shape (batch, time, input_dim).
    :param target: (torch.Tensor) Target labels.
    :param res_dir: (str) Directory for hidden state statistics.
    :param hidden_stats: (bool) Log mean hidden state norms and distances
        to the final state, both before and after activation.
    :return: tuple: Loss and accuracy as floats.
    """
    with torch.no_grad():
        # -- predict
        prediction, hidden = model(sequence, return_hidden=True)

        # -- compute stats
        loss = loss_func(prediction, target)

        # -- compute accuracy
        acc = accuracy(prediction, target)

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
        Context manager for profiling the model.

    This function is used to profile the model. It uses the
    `torch.autograd.profiler.profile` function to profile the model and
    prints the results to the console.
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

