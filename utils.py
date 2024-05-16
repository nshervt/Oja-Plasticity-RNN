import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.nn import functional as F
from contextlib import contextmanager
from torch.nn.utils.rnn import pad_sequence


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
