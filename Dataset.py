import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from deleteme import mazeGeneratorI as mg  # todo: this will be replaced with our own dataset


class MazeDataset(Dataset):  # fixme: change name based on the dataset type
    def __init__(self, n_data, train, goal_steps=20, delay_steps=10, choices_steps=20):

        # todo: this will be replaced with our own dataset
        generator = mg(goal_steps, delay_steps, choices_steps)

        if train:
            trial, decision = generator.construct_numpy_data(number_of_problems=n_data)
        else:
            trial, decision = generator.construct_numpy_data(number_of_problems=n_data)

        self.trial, self.decision = torch.tensor(trial), torch.tensor(decision).argmax(dim=1)

    def __len__(self):
        return len(self.trial)

    def __getitem__(self, idx):
        return self.trial[idx], self.decision[idx]
