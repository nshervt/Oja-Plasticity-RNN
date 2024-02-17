import torch
import numpy as np

import matplotlib.pyplot as plt
from torch.nn import functional as F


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


def accuracy(pred, target, res_dir, epoch):  # todo: make this function more efficient eg torch.eq(pred, label).sum().item()/len(label)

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

    plt.title(f'Accuracy: {correct_quarters / total_samples:.2f}')

    plt.gca().set_aspect('equal')

    plt.savefig(f'{res_dir}/pred_{epoch:04}', bbox_inches='tight')
    plt.close()

    # for x, y in pred:
    #     log([x.cpu(), y.cpu()], f'{res_dir}/pred_{epoch}.txt')

    return correct_quarters / total_samples


def stats(model, loss_func, test_trial, test_label, periods, res_dir, epoch=0):
    with torch.no_grad():
        # -- predict
        decision = model(test_trial)

        # -- compute stats
        # loss = loss_func(decision, test_label, model.rnn1.weight_hh_l0, periods)
        loss = loss_func(decision, test_label, model.W.weight, periods)
        acc = accuracy(decision[:, -1, :], test_label[:, -1, :], res_dir, epoch)  # todo: currently looking at the last frame only

    return loss.item(), acc
