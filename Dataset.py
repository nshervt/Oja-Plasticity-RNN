import os
import torch
import numpy as np
import torch.nn.functional as F

from PIL import Image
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


class DMTSDataset(Dataset):
    def __init__(self):

        # -- set the observation and sample sizes
        self.canvas_size = 80
        image_size = int(np.ceil(0.3 * self.canvas_size))

        # -- data directory
        data_dir = './data/Tiergan-DMTS-20180809'

        # -- store trials
        try:
            # -- get the sample paths
            samples_paths = [f'{data_dir}/samples/{f}' for f in os.listdir(f'{data_dir}/samples')]

            i = 0
            for smpl_1 in samples_paths:
                for smpl_2 in samples_paths:
                    if smpl_1 != smpl_2:

                        # -- sample observation
                        stimulus = self.observation([smpl_1], ['stimulus'], canvas_height=self.canvas_size,
                                                    img_height=image_size)
                        im_stml = Image.fromarray(stimulus)

                        for test_path, label in zip([[smpl_1, smpl_2], [smpl_2, smpl_1]], [[-0.5, 0.5], [0.5, -0.5]]):
                            # -- test observation
                            test = self.observation(test_path, ['test1', 'test2'], canvas_height=self.canvas_size,
                                               img_height=image_size)

                            # -- write images
                            os.makedirs(f'{data_dir}/trials/trial{i + 1:03d}')
                            im_stml.save(f'{data_dir}/trials/trial{i + 1:03d}/stimulus.png')

                            im_tst = Image.fromarray(test)
                            im_tst.save(f'{data_dir}/trials/trial{i + 1:03d}/test.png')

                            # -- store label
                            with open(f'{data_dir}/trials/trial{i + 1:03d}/label.txt', 'w') as f:
                                f.write(f'{label[0]} {label[1]}')

                            i += 1
        except FileExistsError:
            pass

        self.trials_path = [f'{data_dir}/trials/{f}' for f in os.listdir(f'{data_dir}/trials')]
        # fixme: Seems it is standard to represent 0.5 s with 30 timesteps. Change if necessary.
        self.periods = [{'name': 'delay', 'duration': 3},  # todo: optionally pass through input argument.
                        {'name': 'stimulus', 'duration': 3},
                        {'name': 'delay', 'duration': 12},
                        {'name': 'test', 'duration': 3}]

    def compute_offset(self, canvas_height, width, height, sample_type):

        # -- look up the offset
        if sample_type == 'stimulus':
            x_offset = (canvas_height - width) // 2
            y_offset = (canvas_height - height) // 2
        elif sample_type == 'test1':
            x_offset = (canvas_height // 2 - width) // 2
            y_offset = (canvas_height // 2 - height) // 2
        elif sample_type == 'test2':
            x_offset = canvas_height // 2 + (canvas_height // 2 - width) // 2
            y_offset = canvas_height // 2 + (canvas_height // 2 - height) // 2
        else:
            raise ValueError('Invalid sample type')

        return x_offset, y_offset

    def load_image(self, image_path, image_height, bg_color=None):

        # -- load image
        image = Image.open(image_path)

        # -- add background color
        if bg_color is not None:
            image.paste((*bg_color, 255), mask=image.split()[-1].point(lambda p: 255 if p == 0 else 0))

        # -- resize image
        width, height = image.size

        return image.resize((int(np.ceil(width / height * image_height)), image_height), Image.ANTIALIAS)

    def observation(self, image_paths, image_types, canvas_height=100, img_height=30, bg_color=None):

        # -- create blank canvas
        if bg_color is None:
            bg_color = [128, 128, 128]
        canvas = np.full((canvas_height, canvas_height, 4), (*bg_color, 255), dtype=np.uint8)

        for image_path, image_type in zip(image_paths, image_types):
            # -- Load the image
            image = self.load_image(image_path, img_height, bg_color)

            # -- calculate image offset on the canvas
            width, height = image.size
            x_offset, y_offset = self.compute_offset(canvas_height, width, height, image_type)

            # -- paste the image onto the canvas
            canvas[y_offset:y_offset + height, x_offset:x_offset + width, :] = np.array(image)

        return canvas[:, :, :3]

    def generate_trial(self, stimulus, test, label):

        # -- construct trial
        observation, decision = [], []

        for period in self.periods:

            if period['name'] == 'stimulus':
                for t in range(period['duration']):
                    # -- construct trial observation
                    observation.append(stimulus)

                    # -- construct trial decision
                    decision.append([0., 0.])

            elif period['name'] == 'test':
                for t in range(period['duration']):
                    # -- construct trial observation
                    observation.append(test)

                    # -- construct trial decision
                    decision.append(label)

            elif period['name'] == 'delay':
                for t in range(period['duration']):
                    # -- construct trial observation
                    # todo: make bg_color = (128, 128, 128) an argument later throughout the code
                    observation.append(np.full((self.canvas_size, self.canvas_size, 3), (128, 128, 128), dtype=np.uint8))

                    # -- construct trial decision
                    decision.append([0., 0.])

        return observation, decision

    def __len__(self):
        return len(self.trials_path)

    def __getitem__(self, idx):

        # todo: review implementations below, test it by running the script below.
        # -- open sample
        stimulus = np.array(Image.open(self.trials_path[idx] + '/stimulus.png'))

        # -- open test
        test = np.array(Image.open(self.trials_path[idx] + '/test.png'))

        # -- open label
        with open(self.trials_path[idx] + '/label.txt', 'r') as f:
            label = [float(x) for x in f.read().split()]

        # -- generate trial
        observation, decision = self.generate_trial(stimulus, test, label)

        return np.array(observation), np.array(decision)  # todo: make torch later, maybe define transform in __init__


class DataProcess:
    """
        processor class.

    """
    def __init__(self, n_seq, batch_size):
        """
            Initialize the DataProcess object.

        """
        self.n_seq = n_seq
        self.batch_size = batch_size

    def __call__(self, trial, label):
        """
            Processing data.

        """
        # -- reshape  # fixme: can we write this with one reshape only?
        trial = trial.view(self.batch_size, self.n_seq, *trial.shape[1:]).reshape(self.batch_size, -1, *trial.shape[2:])
        label = label.view(self.batch_size, self.n_seq, *label.shape[1:]).reshape(self.batch_size, -1, *label.shape[2:])

        return trial.float(), label.float()

    def reversed(self, decision, label):
        """
            Reversing the processing.

        """
        # -- reshape
        decision = decision.view(self.batch_size, self.n_seq, -1, *decision.shape[2:]).\
            reshape(self.batch_size*self.n_seq, -1, *decision.shape[2:])
        label = label.view(self.batch_size, self.n_seq, -1, *label.shape[2:]).\
            reshape(self.batch_size*self.n_seq, -1, *label.shape[2:])

        return decision, label
