import os
import torch
import random
import numpy as np
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset


class MultItemSeqDataset(Dataset):
    def __init__(self, fps=300):
        """
            Initialize the MultItemSeqDataset object.

        """

        # -- set object and screen size for observation
        self.canvas_size = 80
        image_size = int(np.ceil(0.3 * self.canvas_size))
        self.transform = transforms.Compose([transforms.ToTensor()])  # todo: consider transforms.Resize((dim, dim))

        # -- dataset params
        data_dir = './data/SeqMultiWM'
        self.periods = [{'name': 'fixation', 'duration': int(1.0 * fps)},
                        {'name': 'stimulus_1', 'duration': int(0.5 * fps)},
                        {'name': 'delay', 'duration': int(1.0 * fps)},
                        {'name': 'stimulus_2', 'duration': int(0.5 * fps)},
                        {'name': 'delay', 'duration': int(1.0 * fps)},
                        {'name': 'test_1', 'duration': int(0.5 * fps)},
                        {'name': 'delay', 'duration': int(1.0 * fps)},
                        {'name': 'test_2', 'duration': int(0.5 * fps)}]

        # -- list samples (and distractors)
        samples = [f'{data_dir}/samples/{f}' for f in os.listdir(f'{data_dir}/samples')]
        samples.sort()

        # -- generate trials
        self.observation, self.decision = [], []
        for obj_1 in samples:
            for obj_2 in samples:
                for obj_3 in samples:
                    for obj_4 in samples:

                        # -- observations
                        stimulus_1 = self.generate_obs([obj_1], ['center'], img_height=image_size)
                        stimulus_2 = self.generate_obs([obj_2], ['center'], img_height=image_size)
                        test_1 = self.generate_obs([obj_3], ['center'], img_height=image_size)
                        test_2 = self.generate_obs([obj_4], ['center'], img_height=image_size)

                        # -- label
                        label = 1
                        if obj_1 == obj_3 and obj_2 == obj_4:
                            label = 0

                        # -- generate trial
                        observation, decision = self.generate_trial(stimulus_1, stimulus_2, test_1, test_2, label)

                        self.observation.append(observation)
                        self.decision.append(decision)

    def compute_offset(self, width, height, sample_type):

        # -- look up the offset
        if sample_type == 'center':
            x_offset = (self.canvas_size - width) // 2
            y_offset = (self.canvas_size - height) // 2
        elif sample_type == 'upper left':
            x_offset = (self.canvas_size // 2 - width) // 2
            y_offset = (self.canvas_size // 2 - height) // 2
        elif sample_type == 'lower right':
            x_offset = self.canvas_size // 2 + (self.canvas_size // 2 - width) // 2
            y_offset = self.canvas_size // 2 + (self.canvas_size // 2 - height) // 2
        else:
            raise ValueError('Invalid location.')

        return x_offset, y_offset

    def load_image(self, image_path, image_height, bg_color=None):

        # -- load image
        image = Image.open(image_path)

        # -- add background color
        if bg_color is not None:
            image.paste((*bg_color, 255), mask=image.split()[-1].point(lambda p: 255 if p == 0 else 0))

        # -- resize image
        width, height = image.size

        if int(np.ceil(width / height * image_height)) > self.canvas_size // 2:
            return image.resize((image_height, int(np.ceil(height / width * image_height))), Image.LANCZOS)
        else:
            return image.resize((int(np.ceil(width / height * image_height)), image_height), Image.LANCZOS)

    def generate_obs(self, image_paths, image_pos, img_height=30, bg_color=None):

        # -- create blank canvas
        if bg_color is None:
            bg_color = [255, 255, 255]
        canvas = np.full((self.canvas_size, self.canvas_size, 4), (*bg_color, 255), dtype=np.uint8)

        for image_path, image_pos_ in zip(image_paths, image_pos):
            # -- Load the image
            image = self.load_image(image_path, img_height, bg_color)

            # -- calculate image offset on the canvas
            width, height = image.size
            x_offset, y_offset = self.compute_offset(width, height, image_pos_)

            # -- paste the image onto the canvas
            canvas[y_offset:y_offset + height, x_offset:x_offset + width, :] = np.array(image)

        return self.transform(canvas[:, :, :3])

    def generate_trial(self, stimulus_1, stimulus_2, test_1, test_2, label):

        # -- construct trial observation and decision
        observation, decision = [], []
        for period in self.periods:
            if period['name'] == 'delay' or period['name'] == 'fixation':
                observation.append(torch.full((period['duration'], 3, self.canvas_size, self.canvas_size), 1.))
                decision.append(torch.tensor([1]).repeat(period['duration'], 1))

            elif period['name'] == 'stimulus_1':
                observation.append(stimulus_1.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor([1]).repeat(period['duration'], 1))

            elif period['name'] == 'stimulus_2':
                observation.append(stimulus_2.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor([1]).repeat(period['duration'], 1))

            elif period['name'] == 'test_1':
                observation.append(test_1.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor([1]).repeat(period['duration'], 1))

            elif period['name'] == 'test_2':
                observation.append(test_2.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor([label]).repeat(period['duration'], 1))

        if bool(label):
            observation.append(torch.full((self.periods[0]['duration'], 3, self.canvas_size, self.canvas_size), 1.))
            decision.append(torch.tensor([1]).repeat(self.periods[0]['duration'], 1))

            observation.append(stimulus_1.repeat(self.periods[1]['duration'], 1, 1, 1))
            decision.append(torch.tensor([1]).repeat(self.periods[1]['duration'], 1))

            observation.append(torch.full((self.periods[2]['duration'], 3, self.canvas_size, self.canvas_size), 1.))
            decision.append(torch.tensor([1]).repeat(self.periods[2]['duration'], 1))

            observation.append(stimulus_2.repeat(self.periods[3]['duration'], 1, 1, 1))
            decision.append(torch.tensor([0]).repeat(self.periods[3]['duration'], 1))

        return torch.cat(observation), torch.cat(decision)

    def __len__(self):
        return len(self.observation)

    def __getitem__(self, idx):
        return self.observation[idx], self.decision[idx]


class DMTSDataset(Dataset):
    def __init__(self, fps=300, distract=False, t_distract=0.25, p_distract=0.5, p_distractor_a=0.5,
                 post_process=False):
        """
            Initialize the DMTSDataset object.

        """

        # -- set object and screen size for observation
        self.canvas_size = 70
        image_size = int(np.ceil(0.3 * self.canvas_size))
        self.transform = transforms.Compose([transforms.ToTensor()])  # todo: consider transforms.Resize((dim, dim))

        # -- dataset params
        data_dir = './data/Tiergan-DMTS-20181205' if distract else './data/Tiergan-DMTS-20180809'
        self.periods = [{'name': 'fixation', 'duration': int(0.5*fps)},
                        {'name': 'stimulus', 'duration': int(0.5*fps)},
                        {'name': 'delay'},
                        {'name': 'test', 'duration': int(0.5*fps)}]
        self.distract_frame = int(t_distract*fps)

        # -- list samples (and distractors)
        samples = [f'{data_dir}/samples/{f}' for f in os.listdir(f'{data_dir}/samples')]
        samples.sort()
        if distract:
            distractors, samples = samples[-2:], samples[:-2]

        # -- generate trials
        self.observation, self.decision = [], []

        # -- set delay time
        for t_delay in [1., 1.41, 2., 2.83, 4.]:
            self.periods[2]['duration'] = int(t_delay * fps)

            # -- set stimulus and test samples
            for stimulus_ in samples:
                remaining_samples = [s for s in samples if s != stimulus_]
                for test_ in remaining_samples:

                    # -- generate observations
                    stimulus = self.generate_obs([stimulus_], ['center'], img_height=image_size)
                    for tests_, label in zip([[stimulus_, test_], [test_, stimulus_]], [[-0.5, 0.5], [0.5, -0.5]]):
                        test = self.generate_obs(tests_, ['upper left', 'lower right'], img_height=image_size)

                        # -- set distractor
                        if distract:
                            for distractor_ in distractors:
                                if post_process:
                                    distractor = self.generate_obs([distractor_], ['center'], img_height=image_size)
                                else:
                                    if random.choices([True, False], weights=[p_distract, 1 - p_distract])[0]:
                                        distractor_ = random.choices(distractors, weights=[p_distractor_a, 1 - p_distractor_a])[0]
                                        distractor = self.generate_obs([distractor_], ['center'], img_height=image_size)
                                    else:
                                        distractor = None

                                # -- generate trial
                                observation, decision = self.generate_trial(stimulus, test, distractor, label)

                                self.observation.append(observation)
                                self.decision.append(decision)

                                if not post_process:
                                    break
                        if post_process:
                            break
                    if post_process:
                        break

    def compute_offset(self, width, height, sample_type):

        # -- look up the offset
        if sample_type == 'center':
            x_offset = (self.canvas_size - width) // 2
            y_offset = (self.canvas_size - height) // 2
        elif sample_type == 'upper left':
            x_offset = (self.canvas_size // 2 - width) // 2
            y_offset = (self.canvas_size // 2 - height) // 2
        elif sample_type == 'lower right':
            x_offset = self.canvas_size // 2 + (self.canvas_size // 2 - width) // 2
            y_offset = self.canvas_size // 2 + (self.canvas_size // 2 - height) // 2
        else:
            raise ValueError('Invalid location.')

        return x_offset, y_offset

    def load_image(self, image_path, image_height, bg_color=None):

        # -- load image
        image = Image.open(image_path)

        # -- add background color
        if bg_color is not None:
            image.paste((*bg_color, 255), mask=image.split()[-1].point(lambda p: 255 if p == 0 else 0))

        # -- resize image
        width, height = image.size

        if int(np.ceil(width / height * image_height)) > self.canvas_size // 2:
            return image.resize((image_height, int(np.ceil(height / width * image_height))), Image.LANCZOS)
        else:
            return image.resize((int(np.ceil(width / height * image_height)), image_height), Image.LANCZOS)

    def generate_obs(self, image_paths, image_pos, img_height=30, bg_color=None):

        # -- create blank canvas
        if bg_color is None:
            bg_color = [128, 128, 128]
        canvas = np.full((self.canvas_size, self.canvas_size, 4), (*bg_color, 255), dtype=np.uint8)

        for image_path, image_pos_ in zip(image_paths, image_pos):
            # -- Load the image
            image = self.load_image(image_path, img_height, bg_color)

            # -- calculate image offset on the canvas
            width, height = image.size
            x_offset, y_offset = self.compute_offset(width, height, image_pos_)

            # -- paste the image onto the canvas
            canvas[y_offset:y_offset + height, x_offset:x_offset + width, :] = np.array(image)

        return self.transform(canvas[:, :, :3])

    def generate_trial(self, stimulus, test, distractor, label):

        # -- construct trial observation and decision
        observation, decision = [], []
        for period in self.periods:
            if period['name'] == 'fixation':
                observation.append(torch.full((period['duration'], 3, self.canvas_size, self.canvas_size), 128. / 255))
                decision.append(torch.tensor([0., 0.]).repeat(period['duration'], 1))

            elif period['name'] == 'stimulus':
                observation.append(stimulus.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor([0., 0.]).repeat(period['duration'], 1))

            elif period['name'] == 'test':
                observation.append(test.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor(label).repeat(period['duration'], 1))

            elif period['name'] == 'delay':
                if distractor is not None:
                    observation.append(torch.full((period['duration'] // 2, 3, self.canvas_size, self.canvas_size),
                                                  128. / 255))
                    observation.append(distractor.repeat(self.distract_frame, 1, 1, 1))
                    observation.append(torch.full((int(np.ceil(period['duration'] / 2)) - self.distract_frame, 3,
                                                   self.canvas_size, self.canvas_size), 128. / 255))
                else:
                    observation.append(torch.full((period['duration'], 3, self.canvas_size, self.canvas_size),
                                                  128. / 255))
                decision.append(torch.tensor([0., 0.]).repeat(period['duration'], 1))

        return torch.cat(observation), torch.cat(decision)

    def __len__(self):
        return len(self.observation)

    def __getitem__(self, idx):
        return self.observation[idx], self.decision[idx]


class DMTSDataset_old(Dataset):
    def __init__(self, fps=300, distract=False, t_delay=2., t_distract=0.25, p_distract=0.5, p_distractor_a=0.5):
        """
            Initialize the DMTSDataset object.

        """

        # -- set object and screen size for observation
        self.canvas_size = 80
        image_size = int(np.ceil(0.3 * self.canvas_size))
        self.transform = transforms.Compose([transforms.ToTensor()])  # todo: consider transforms.Resize((dim, dim))

        # -- dataset params
        data_dir = './data/Tiergan-DMTS-20181205' if distract else './data/Tiergan-DMTS-20180809'
        self.periods = [{'name': 'fixation', 'duration': int(0.5*fps)},
                        {'name': 'stimulus', 'duration': int(0.5*fps)},
                        {'name': 'delay', 'duration': int(t_delay*fps)},
                        {'name': 'test', 'duration': int(0.5*fps)}]
        self.distract_frame = int(t_distract*fps)

        # -- list samples (and distractors)
        samples = [f'{data_dir}/samples/{f}' for f in os.listdir(f'{data_dir}/samples')]
        samples.sort()
        if distract:
            distractors, samples = samples[-2:], samples[:-2]

        # -- generate trials
        self.observation, self.decision = [], []
        for stimulus_ in samples:

            # -- exclude the stimulus sample from the rest of the samples
            remaining_samples = [s for s in samples if s != stimulus_]
            for test_ in remaining_samples:
                # -- sample observation
                stimulus = self.generate_obs([stimulus_], ['center'], img_height=image_size)
                for tests_, label in zip([[stimulus_, test_], [test_, stimulus_]], [[-0.5, 0.5], [0.5, -0.5]]):
                    # -- test observation
                    test = self.generate_obs(tests_, ['upper left', 'lower right'], img_height=image_size)

                    # -- distractor observation
                    if distract and random.choices([True, False], weights=[p_distract, 1 - p_distract])[0]:
                        # -- select distractor
                        distractor_ = random.choices(distractors, weights=[p_distractor_a, 1 - p_distractor_a])[0]
                        distractor = self.generate_obs([distractor_], ['center'], img_height=image_size)
                    else:
                        distractor = None

                    # -- generate trial
                    observation, decision = self.generate_trial(stimulus, test, distractor, label)

                    self.observation.append(observation)
                    self.decision.append(decision)

    def compute_offset(self, width, height, sample_type):

        # -- look up the offset
        if sample_type == 'center':
            x_offset = (self.canvas_size - width) // 2
            y_offset = (self.canvas_size - height) // 2
        elif sample_type == 'upper left':
            x_offset = (self.canvas_size // 2 - width) // 2
            y_offset = (self.canvas_size // 2 - height) // 2
        elif sample_type == 'lower right':
            x_offset = self.canvas_size // 2 + (self.canvas_size // 2 - width) // 2
            y_offset = self.canvas_size // 2 + (self.canvas_size // 2 - height) // 2
        else:
            raise ValueError('Invalid location.')

        return x_offset, y_offset

    def load_image(self, image_path, image_height, bg_color=None):

        # -- load image
        image = Image.open(image_path)

        # -- add background color
        if bg_color is not None:
            image.paste((*bg_color, 255), mask=image.split()[-1].point(lambda p: 255 if p == 0 else 0))

        # -- resize image
        width, height = image.size

        if int(np.ceil(width / height * image_height)) > self.canvas_size // 2:
            return image.resize((image_height, int(np.ceil(height / width * image_height))), Image.LANCZOS)
        else:
            return image.resize((int(np.ceil(width / height * image_height)), image_height), Image.LANCZOS)

    def generate_obs(self, image_paths, image_pos, img_height=30, bg_color=None):

        # -- create blank canvas
        if bg_color is None:
            bg_color = [128, 128, 128]
        canvas = np.full((self.canvas_size, self.canvas_size, 4), (*bg_color, 255), dtype=np.uint8)

        for image_path, image_pos_ in zip(image_paths, image_pos):
            # -- Load the image
            image = self.load_image(image_path, img_height, bg_color)

            # -- calculate image offset on the canvas
            width, height = image.size
            x_offset, y_offset = self.compute_offset(width, height, image_pos_)

            # -- paste the image onto the canvas
            canvas[y_offset:y_offset + height, x_offset:x_offset + width, :] = np.array(image)

        return self.transform(canvas[:, :, :3])

    def generate_trial(self, stimulus, test, distractor, label):

        # -- construct trial observation and decision
        observation, decision = [], []
        for period in self.periods:
            if period['name'] == 'fixation':
                observation.append(torch.full((period['duration'], 3, self.canvas_size, self.canvas_size), 128. / 255))
                decision.append(torch.tensor([0., 0.]).repeat(period['duration'], 1))

            elif period['name'] == 'stimulus':
                observation.append(stimulus.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor([0., 0.]).repeat(period['duration'], 1))

            elif period['name'] == 'test':
                observation.append(test.repeat(period['duration'], 1, 1, 1))
                decision.append(torch.tensor(label).repeat(period['duration'], 1))

            elif period['name'] == 'delay':
                if distractor is not None:
                    observation.append(torch.full((period['duration'] // 2, 3, self.canvas_size, self.canvas_size),
                                                  128. / 255))
                    observation.append(distractor.repeat(self.distract_frame, 1, 1, 1))
                    observation.append(torch.full((int(np.ceil(period['duration'] / 2)) - self.distract_frame, 3,
                                                   self.canvas_size, self.canvas_size), 128. / 255))
                else:
                    observation.append(torch.full((period['duration'], 3, self.canvas_size, self.canvas_size),
                                                  128. / 255))
                decision.append(torch.tensor([0., 0.]).repeat(period['duration'], 1))

        return torch.cat(observation), torch.cat(decision)

    def __len__(self):
        return len(self.observation)

    def __getitem__(self, idx):
        return self.observation[idx], self.decision[idx]

    
class DataProcess:
    """
        processor class.

    """
    def __init__(self, n_seq, batch_size, device='cpu'):
        """
            Initialize the DataProcess object.

        """
        self.n_seq = n_seq
        self.batch_size = batch_size
        self.device = device

    def __call__(self, trial, target):
        """
            Processing data.

        """
        # -- reshape
        if self.n_seq > 1:  # todo: check if still works with n_seq>1
            trial = trial.view(self.batch_size, self.n_seq, *trial.shape[1:]).reshape(self.batch_size, -1, *trial.shape[2:])
            target = target.view(self.batch_size, self.n_seq, *target.shape[1:]).reshape(self.batch_size, -1, *target.shape[2:])

        return trial.to(self.device), target.to(self.device)

    def reversed(self, decision, target):
        """
            Reversing the processing.

        """
        # -- reshape
        if self.n_seq > 1:  # todo: check if still works with n_seq>1
            decision = decision.view(self.batch_size, self.n_seq, -1, *decision.shape[2:]).\
                reshape(self.batch_size*self.n_seq, -1, *decision.shape[2:])
            target = target.view(self.batch_size, self.n_seq, -1, *target.shape[2:]).\
                reshape(self.batch_size * self.n_seq, -1, *target.shape[2:])

        return decision, target
