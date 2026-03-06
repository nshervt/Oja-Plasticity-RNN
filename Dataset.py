import torch
import torch.nn.functional as F

from torch.utils.data import Dataset


class AdditionDataset(Dataset):
    """
        Addition task dataset.

    A binary mask selects one value from each half of the sequence.
    The target is the sum of the two selected values.
    """
    def __init__(self, N, T, device):
        """
            Generate addition samples.

        :param N: (int) Number of samples.
        :param T: (int) Sequence length. Must be positive and even.
        :param device: (str or torch.device) Device for the tensors.
        """
        # -- construct masking signal
        mask_signal = []
        for i in range(2):
            mask_signal.append(F.one_hot(torch.randint(low=0, high=T // 2, size=(N,), device=device), num_classes=T // 2))
        mask_signal = torch.cat(mask_signal, dim=1)

        # -- concatenate random and mask signals and compute target
        self.x = torch.stack((torch.rand(N, T, device=device), mask_signal), dim=2)
        self.y = torch.einsum('nt,nt->n', self.x[:, :, 0], self.x[:, :, 1])

    def __len__(self):
        """
            Count samples.

        :return: int: Number of sequences in the dataset.
        """
        return len(self.x)

    def __getitem__(self, idx):
        """
            Retrieve addition sample.

        :param idx: (int) Sample index.
        :return: tuple: Input of shape (T, 2) containing values and mask,
            and the scalar sum of the selected values.
        """
        return self.x[idx], self.y[idx]


class CopyingDataset(Dataset):
    """
        Copying task dataset.

    After the recall cue (9), the target repeats the first ten input
    symbols in order. All earlier target values are zero.
    """
    def __init__(self, N, T, device):
        """
            Generate copying samples.

        :param N: (int) Number of samples.
        :param T: (int) Delay in time steps, including the recall cue.
        :param device: (str or torch.device) Device for the tensors.
        """
        # -- input signal
        self.x = torch.zeros(N, T + 20, device=device).long()
        self.x[:, :10] = torch.randint(low=1, high=9, size=(N, 10), device=device)
        self.x[:, -11] = 9

        # -- target signal
        self.y = torch.zeros(N, T + 20, device=device).long()
        self.y[:, -10:] = self.x[:, :10]

        # -- input to one-hot
        self.x = F.one_hot(self.x, num_classes=10).float()

    def __len__(self):
        """
            Count samples.

        :return: int: Number of sequences in the dataset.
        """
        return len(self.x)

    def __getitem__(self, idx):
        """
            Retrieve copying sample.

        :param idx: (int) Sample index.
        :return: tuple: One-hot input of shape (T + 20, 10) and target
            class indices of shape (T + 20,).
        """
        return self.x[idx], self.y[idx]


class DataProcess:
    """
        Sequence batch processor.
    """
    def __init__(self, n_seq, batch_size, device='cpu'):
        """
            Configure sequence batches.

        :param n_seq: (int) Number of sequences to join end to end.
        :param batch_size: (int) Number of groups in the resulting batch.
        :param device: (str or torch.device) Destination for inputs and
            targets. Defaults to CPU.
        """
        self.n_seq = n_seq
        self.batch_size = batch_size
        self.device = device

    def __call__(self, trial, target):
        """
            Join sequences over time.

        :param trial: (torch.Tensor) Inputs of shape
            (batch_size * n_seq, time, ...).
        :param target: (torch.Tensor) Corresponding targets.
        :return: tuple: Inputs and targets grouped into batches of shape
            (batch_size, n_seq * time, ...) on the configured device.
        """
        # -- reshape
        if self.n_seq > 1:
            trial = trial.view(self.batch_size, self.n_seq, *trial.shape[1:]).reshape(self.batch_size, -1, *trial.shape[2:])
            target = target.view(self.batch_size, self.n_seq, *target.shape[1:]).reshape(self.batch_size, -1, *target.shape[2:])

        return trial.to(self.device), target.to(self.device)

    def reversed(self, decision, target):
        """
            Split joined sequences.

        :param decision: (torch.Tensor) Predictions of shape
            (batch_size, n_seq * time, ...).
        :param target: (torch.Tensor) Corresponding grouped targets.
        :return: tuple: Predictions and targets for individual sequences
            of shape (batch_size * n_seq, time, ...).
        """
        # -- reshape
        if self.n_seq > 1:
            decision = decision.view(self.batch_size, self.n_seq, -1, *decision.shape[2:]).\
                reshape(self.batch_size * self.n_seq, -1, *decision.shape[2:])
            target = target.view(self.batch_size, self.n_seq, -1, *target.shape[2:]).\
                reshape(self.batch_size * self.n_seq, -1, *target.shape[2:])

        return decision, target

