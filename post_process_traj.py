import os
import torch
import numpy as np
import scipy.signal as scs

from scipy.ndimage import convolve1d
from torch.utils.data import DataLoader, Subset

from main import MyModel
from Dataset import DMTSDataset
from utils import accuracy, my_collate_fn, read_args_file

# -- set seed
np.random.seed(0)
torch.manual_seed(0)


def get_data(fps):

    # -- load data
    dataset = DMTSDataset(fps=fps, distract=True, t_distract=0.25, post_process=True)
    sample_idx = [i for i in range(80)]
    trials = DataLoader(Subset(dataset, sample_idx), batch_size=1, collate_fn=my_collate_fn)
    trials_test = DataLoader(Subset(dataset, sample_idx), batch_size=80, collate_fn=my_collate_fn)

    return trials, trials_test


def get_hidden_states(res_dir, trials, trials_test, args, pre_activation=False, smooth=True, smooth_std=0.03,
                      smooth_win=10):

    # -- load model
    model = MyModel(input_size=125, hidden_size=int(args['hh_dim']), alph=float(args['alph']),
                    hh_init='orth', rnn_activation=args['rnn_activation'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # todo: add mps later
    state_dict = torch.load(f'{res_dir}/model.pth', map_location=device)
    model.load_state_dict(state_dict)

    # -- load hidden states
    model.eval()
    hidden_states = []
    for i, (trial, target, lengths) in enumerate(trials):
        with torch.no_grad():
            decision, hidden_state = model(trial.to(device), return_hidden=True)

        if not pre_activation:
            hidden_state = model.rnn.g(hidden_state)

        # -- store hidden states
        acc = accuracy(decision, target, torch.tensor(lengths), res_dir, None)
        if acc == 1:

            if smooth:
                bin_length = 1. / int(args['fps'])
                win = scs.gaussian(int(smooth_win * smooth_std / bin_length), smooth_std / bin_length)
                win = win / np.sum(win)

                mat = hidden_state.squeeze(0).detach().cpu().numpy()
                out = convolve1d(mat, win, axis=0, output=np.float32, mode='reflect')
                hidden_state = torch.tensor(out).unsqueeze(0)

            hidden_states.append(hidden_state.squeeze(0).detach().cpu().numpy())

    # -- plot predictions
    for i, (trial, target, lengths) in enumerate(trials_test):
        with torch.no_grad():
            decision, _ = model(trial.to(device), return_hidden=True)
        _ = accuracy(decision, target, torch.tensor(lengths), res_dir, 'predictions')

    # -- separate conditions by length
    task_conditions = {l: [] for l in sorted(set(len(vec) for vec in hidden_states))}
    for hidden_state in hidden_states:
        task_conditions[len(hidden_state)].append(hidden_state)

    # -- store trial averages
    np.save(f'{res_dir}/task_conditions.npy', task_conditions)


if __name__ == '__main__':
    # -- get directories
    for test_name in ['test_9']:
        res_dirs = [f'./results/results_/{test_name}/{d}' for d in os.listdir(f'./results/results_/{test_name}/')
                        if os.path.isdir(f'./results/results_/{test_name}/{d}')]

        # -- get data
        trials, trials_test = get_data(fps=300)

        # -- get hidden states
        for res_dir in res_dirs:
            if True:
                print(res_dir)

                # -- load args
                args = read_args_file(f'{res_dir}/args.txt')
                if int(args['fps']) != 300:
                    trials, trials_test = get_data(fps=int(args['fps']))

                # -- get hidden states
                try:
                    get_hidden_states(res_dir, trials, trials_test, args)
                except:
                    pass
