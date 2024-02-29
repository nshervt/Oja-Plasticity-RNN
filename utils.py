import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.nn import functional as F
from contextlib import contextmanager


def log(data, filename):
    with open(filename, 'a') as f:
        np.savetxt(f, np.array(data), newline=' ', fmt='%0.6f')
        f.writelines('\n')


def get_quadrant(coord):
    x, y = coord[:, 0], coord[:, 1]
    quarter = np.where((np.abs(x) > 1) | (np.abs(y) > 1), 5,
                       np.where((x >= 0) & (y >= 0), 1,
                                np.where((x < 0) & (y >= 0), 2,
                                         np.where((x < 0) & (y < 0), 3, 4))))
    return quarter


def accuracy(pred, target, res_dir, file_name):  # todo: make this function more efficient eg torch.eq(pred, label).sum().item()/len(label)

    # -- compute accuracy
    pred_quad, target_quad = get_quadrant(pred.cpu()), get_quadrant(target.cpu())
    acc = np.equal(pred_quad, target_quad).sum().item() / len(pred)

    # -- plot correct saccades
    correct_indices = np.where(pred_quad == target_quad)[0]
    plt.plot(pred[correct_indices, 0].cpu(), pred[correct_indices, 1].cpu(), 'go')

    # -- plot incorrect saccades
    incorrect_indices = np.where(pred_quad != target_quad)[0]
    plt.plot(pred[incorrect_indices, 0].cpu(), pred[incorrect_indices, 1].cpu(), 'rx')

    # -- plot settings
    plt.plot(target[:, 0].cpu(), target[:, 1].cpu(), 'k^')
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


def stats(model, loss_func, trial, target, periods, res_dir, epoch=0):
    with torch.no_grad():
        # -- predict
        decision = model(trial)

        # -- compute stats
        # loss = loss_func(decision, test_label, model.rnn1.weight_hh_l0, periods)
        loss = loss_func(decision, target, model.W.weight, periods)
        acc = accuracy(decision[:, -1, :], target[:, -1, :], res_dir, f'pred_{epoch:05}')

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
