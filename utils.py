import torch
import numpy as np

from torch.nn import functional as F


def log(data, filename):
    with open(filename, 'a') as f:
        np.savetxt(f, np.array(data), newline=' ', fmt='%0.6f')
        f.writelines('\n')


def get_quarter(coord):
    x, y = coord
    if x >= 0 and y >= 0:
        return 1
    elif x < 0 and y >= 0:
        return 2
    elif x < 0 and y < 0:
        return 3
    else:
        return 4


def accuracy(pred, target):  # todo: make this function more efficient eg torch.eq(pred, label).sum().item()/len(label)

    total_samples = pred.shape[0]
    correct_quarters = 0
    for pred_coord, target_coord in zip(pred, target):
        pred_quarter = get_quarter(pred_coord)
        target_quarter = get_quarter(target_coord)
        if pred_quarter == target_quarter:
            correct_quarters += 1

    return correct_quarters / total_samples


def stats(model, loss_func, test_trial, test_label, periods):
    with torch.no_grad():
        # -- predict
        decision = model(test_trial)

        # -- compute stats
        loss = loss_func(decision, test_label, model.rnn1.weight_hh_l0, periods)
        acc = accuracy(decision[:, -1, :], test_label[:, -1, :])  # todo: currently looking at the last frame only

    return loss.item(), acc
