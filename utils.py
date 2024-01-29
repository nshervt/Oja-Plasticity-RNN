import torch
import numpy as np

from torch.nn import functional as F


def log(data, filename):
    with open(filename, 'a') as f:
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


def stats(model, loss_func, test_trial, test_label):
    with torch.no_grad():
        logits = model(test_trial)
        loss = loss_func(logits, test_label, model.rnn1.weight_hh_l0)

        acc = accuracy(logits, test_label)

    return loss.item(), acc
