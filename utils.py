import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.nn import functional as F
from contextlib import contextmanager


def log(data, filename):
    with open(filename, 'a') as f:
        np.savetxt(f, np.array(data), newline=' ', fmt='%0.6f')
        f.writelines('\n')


def get_quarter(coord):
    x, y = coord
    if abs(x) > 1 or abs(y) > 1:
        return 5
    else:
        if x >= 0 and y >= 0:
            return 1
        elif x < 0 and y >= 0:
            return 2
        elif x < 0 and y < 0:
            return 3
        else:
            return 4


def accuracy(pred, target, res_dir, file_name):  # todo: make this function more efficient eg torch.eq(pred, label).sum().item()/len(label)

    total_samples = pred.shape[0]
    correct_quarters = 0
    for pred_coord, target_coord in zip(pred, target):
        pred_quarter = get_quarter(pred_coord)
        target_quarter = get_quarter(target_coord)
        if pred_quarter == target_quarter:
            correct_quarters += 1

            # -- plot the prediction with a green circle
            plt.plot(pred_coord[0].cpu(), pred_coord[1].cpu(), 'go')
        else:
            # -- plot the prediction with a red x
            plt.plot(pred_coord[0].cpu(), pred_coord[1].cpu(), 'rx')

        # -- plot the target with a black triangle
        plt.plot(target_coord[0].cpu(), target_coord[1].cpu(), 'k^')

    plt.xlim([-1, 1])
    plt.ylim([-1, 1])

    plt.axhline(y=0, color='lightgray', linestyle='--')
    plt.axvline(x=0, color='lightgray', linestyle='--')

    plt.plot([-1, 1], [1, 1], 'lightgray', linestyle='--')
    plt.plot([-1, 1], [-1, -1], 'lightgray', linestyle='--')
    plt.plot([1, 1], [-1, 1], 'lightgray', linestyle='--')
    plt.plot([-1, -1], [-1, 1], 'lightgray', linestyle='--')

    acc = correct_quarters / total_samples

    plt.title(f'Accuracy: {acc:.2f}')

    plt.gca().set_aspect('equal')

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
