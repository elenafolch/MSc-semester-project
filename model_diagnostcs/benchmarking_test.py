'''
Train and test the Fizeau autoencoder, with settings read from an .ini config file.

Usage:
    python benchmarking_test.py                     # uses benchmarking_config.ini next to this script
    python benchmarking_test.py my_other_config.ini # uses the given config file
'''

import sys

# let the machine find the packages
#sys.path.insert(0, "/home/ipa/quanz/user_accounts/espalding/dependencies")

import argparse
import configparser
import logging
import os
import platform
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time

import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch import optim
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # write figures to file without needing a display (e.g. on the cluster)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

from modules_autoencoder import autoenc, ConvBlock, ConvTBlock, InterpConv, outputInterpConv, FizeauDataset
from astropy.io import fits


# names allowed in the config file for the optimizer and the loss
OPTIMIZERS = {
    'AdamW': optim.AdamW,
    'Adam': optim.Adam,
    'SGD': optim.SGD,
}
LOSSES = {
    'L1': (nn.L1Loss, 'L1 (mean absolute error)'),
    'MSE': (nn.MSELoss, 'MSE (mean squared error)'),
}

# plot colours
COLOR_BLUE = '#257de0'
COLOR_ORANGE = '#f47230'
COLOR_GRAY = '#c8c8c8'
COLOR_TEXT_SECONDARY = '#666666'
# one colour per learning rate, always assigned in this order
SERIES_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']


def setup_logging(log_dir='logs', prefix='benchmark'):
    '''
    Log to the console and to a timestamped ``<prefix>_<YYYYmmdd_HHMMSS>.log`` file.

    INPUTS:
    - log_dir (str or Path): Directory for the log file (created if needed)
    - prefix (str): Start of the log file name

    OUTPUTS:
    - log_file (str): Path of the log file
    '''

    # make a dir for the log file if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    # get the current timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    # the log file absolute path
    log_file = os.path.join(log_dir, f'{prefix}_{timestamp}.log')

    # configure
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        # FileHandler: write to the log file
        # StreamHandler: print to screen too
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return log_file


def load_config(config_path):
    '''
    Read the run settings from an .ini config file, convert each one to the
    right type, and check that the names given for the optimizer, loss and
    device are recognized.

    INPUTS:
    - config_path (str or Path): Path of the .ini config file

    OUTPUTS:
    - config (dict): The settings, as {section: {name: value}}
    '''

    # interpolation=None: don't treat '%' in paths as special
    parser = configparser.ConfigParser(interpolation=None)
    # keep the case of option names (e.g. 'N' stays 'N', not 'n')
    parser.optionxform = str
    if not parser.read(config_path):
        raise FileNotFoundError(f'Could not read config file {config_path}')

    def float_list(section, key):
        return [float(v) for v in parser.get(section, key).split(',')]

    def int_list(section, key):
        return [int(v) for v in parser.get(section, key).split(',')]

    # a missing section or key raises configparser.NoSectionError / NoOptionError, naming it
    config = {
        'data': {
            'input_dir': parser.get('data', 'input_dir'),
            'output_dir': parser.get('data', 'output_dir'),
            'fyi_plot_dir': parser.get('data', 'fyi_plot_dir'),
            'N': parser.getint('data', 'N'),
            'training_frac': parser.getfloat('data', 'training_frac'),
            'log_scaling': parser.getboolean('data', 'log_scaling'),
        },
        'training': {
            'learning_rates': float_list('training', 'learning_rates'),
            'batch_size': parser.getint('training', 'batch_size'),
            'training_epochs': parser.getint('training', 'training_epochs'),
            'optimizer': parser.get('training', 'optimizer'),
            'weight_decay': parser.getfloat('training', 'weight_decay'),
            'loss': parser.get('training', 'loss'),
            'device': parser.get('training', 'device'),
        },
        'layer_lrs': {
                    'conv1': parser.getfloat('layer_lrs', 'conv1'),
                    'output': parser.getfloat('layer_lrs', 'output'),      
        },
        'model': {
            'in_channels': parser.getint('model', 'in_channels'),
            'encoder_channels': int_list('model', 'encoder_channels'),
            'decoder_channels': int_list('model', 'decoder_channels'),
            'bottleneck_channels': parser.getint('model', 'bottleneck_channels'),
        },
        'diagnostics': {
            'update_ratio': parser.getboolean('diagnostics', 'update_ratio'),
            'activation_rank': parser.getboolean('diagnostics', 'activation_rank'),
            'residual_spectrum': parser.getboolean('diagnostics', 'residual_spectrum'),
        },
    }

    training = config['training']
    if training['optimizer'] not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{training['optimizer']}'; choose from {list(OPTIMIZERS)}")
    if training['loss'] not in LOSSES:
        raise ValueError(f"Unknown loss '{training['loss']}'; choose from {list(LOSSES)}")
    if training['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError(f"Unknown device '{training['device']}'; choose from ['auto', 'cpu', 'cuda']")

    return config


def layer_output_shapes(model, input_shape):
    '''
    Pass a dummy (all-zero) input through the model and record the output shape
    of each top-level layer.

    INPUTS:
    - model (nn.Module): The model
    - input_shape (tuple): Shape of one input batch, e.g. (1, 1, 60, 60)

    OUTPUTS:
    - output_shapes (dict): {layer name: output shape}
    - latent_shape (tuple): Shape of the latent representation
    - reconstructed_shape (tuple): Shape of the reconstruction
    '''

    output_shapes = {}
    hooks = []
    for name, module in model.named_children():
        def hook(_module, _inputs, output, name=name):
            output_shapes[name] = tuple(output.shape)
        hooks.append(module.register_forward_hook(hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(input_shape, device=next(model.parameters()).device)
            latent, reconstructed, _ = model(dummy)
    finally:
        model.train(was_training)
        for h in hooks:
            h.remove()

    return output_shapes, tuple(latent.shape), tuple(reconstructed.shape)


def log_model_architecture(model, input_shape):
    '''
    Write a clear statement of a model's architecture to the log: a plain-language
    summary, the PyTorch module tree, a layer-by-layer table of output shapes and
    parameter counts (found by passing a dummy input through the model), and the
    total number of parameters.

    INPUTS:
    - model (autoenc): The model to describe
    - input_shape (tuple): Shape of one input batch, e.g. (1, 1, 60, 60)

    OUTPUTS:
    - None (everything goes to the log)
    '''

    # read the channel widths off the model itself, so the summary matches what was built
    enc = [model.conv1.conv, model.conv2.conv, model.conv3.conv, model.conv4.conv]
    dec = [model.convT1.convT, model.convT2.convT, model.convT3.convT, model.convT4.convT]
    enc_channels = ' -> '.join(str(c) for c in [enc[0].in_channels] + [layer.out_channels for layer in enc])
    dec_channels = ' -> '.join(str(c) for c in [dec[0].in_channels] + [layer.out_channels for layer in dec])
    bottleneck = model.bottleneck
    output = model.output

    logging.info('================ MODEL ARCHITECTURE ================')
    logging.info(f'Model class: {model.__class__.__module__}.{model.__class__.__name__}')
    logging.info('Summary: convolutional autoencoder (no skip connections)')
    logging.info('  - Encoder: 4 blocks of [Conv2d(k=3, stride=2, pad=1) + ReLU], '
                 f'channels {enc_channels}; each block halves the image size')
    logging.info('  - Bottleneck (latent): [Conv2d(k=3, stride=2, pad=1) + ReLU], '
                 f'channels {bottleneck[0].in_channels} -> {bottleneck[0].out_channels}')
    logging.info('  - Decoder: 4 blocks of [ConvTranspose2d(k=3, stride=2, pad=1, out_pad=1) + ReLU], '
                 f'channels {dec_channels}; each block doubles the image size')
    logging.info(f'  - Output: ConvTranspose2d({output.in_channels} -> {output.out_channels}, '
                 'k=3, stride=2, pad=3, out_pad=1) + Sigmoid, so outputs lie in [0, 1]')

    # the PyTorch module tree (ReLU/Sigmoid are applied functionally in forward(),
    # so they do not show up here; see the summary above)
    logging.info('PyTorch module tree:')
    for line in str(model).splitlines():
        logging.info(f'  {line}')

    output_shapes, latent_shape, reconstructed_shape = layer_output_shapes(model, input_shape)

    logging.info('Layer-by-layer shapes (batch, channels, height, width):')
    logging.info(f'  {"layer":<12} {"type":<16} {"output shape":<22} {"params":>12}')
    logging.info(f'  {"input":<12} {"-":<16} {str(tuple(input_shape)):<22} {"-":>12}')
    for name, module in model.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        shape = str(output_shapes.get(name, '?'))
        logging.info(f'  {name:<12} {module.__class__.__name__:<16} {shape:<22} {n_params:>12,}')
    logging.info(f'  (the "output" layer shape is before the final Sigmoid)')

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f'Latent representation shape: {latent_shape} '
                 f'({int(np.prod(latent_shape[1:])):,} values per image, vs {int(np.prod(input_shape[1:])):,} input pixels)')
    logging.info(f'Reconstruction shape: {reconstructed_shape}')
    logging.info(f'Total parameters: {n_total:,} (trainable: {n_trainable:,})')
    logging.info('====================================================')


def plot_model_architecture(model, input_shape, out_path):
    '''
    Save an FYI diagram of the autoencoder architecture. Each box is the stack of
    feature maps that flows between layers (box height scaled to the image size,
    box width to log2(channels), labelled with channels x height x width); each
    arrow is a layer, labelled with its name in the code and the operation it
    performs. Brackets mark the encoder, bottleneck and decoder. Shapes come from
    a dummy forward pass, so the diagram matches the layer sizes actually built.

    INPUTS:
    - model (autoenc): The model to draw
    - input_shape (tuple): Shape of one input batch, e.g. (1, 1, 60, 60)
    - out_path (str or Path): Where to save the image (e.g. a .png)

    OUTPUTS:
    - None (the figure is written to out_path)
    '''

    output_shapes, _, _ = layer_output_shapes(model, input_shape)

    colors = {'io': '#B0B0B0', 'enc': '#4C78A8', 'latent': '#F58518', 'dec': '#54A24B'}

    # list the feature-map stacks in order; each (after the input) records the
    # layer that produced it, that layer's role, and the operation it performs
    layers = [{'name': None, 'shape': tuple(input_shape[1:]), 'role': 'io', 'op': None}]
    for name, module in model.named_children():
        if name == 'bottleneck':
            role, op ='latent', 'Conv 4×4\nstride 2\n+ ReLU'
        elif name == 'output':
            role, op = 'io', 'ConvT 3×3\nstride 2\n+ Sigmoid'
        elif isinstance(module, ConvTBlock):
            role, op = 'dec', 'ConvT 4×4\nstride 2\n+ ReLU'
        elif isinstance(module, ConvBlock):
            role, op = 'enc', 'Conv 4×4\nstride 2\n+ ReLU'
        #elif isinstance(module, outputInterConv):
        #    role, op = 'output', 'Interpolation \n Conv 3×3\nstride 2\n+ Sigmoid'
        layers.append({'name': name, 'shape': output_shapes[name][1:], 'role': role, 'op': op})

    # box sizes: height ~ image size, width ~ log2(channels)
    max_hw = max(layer['shape'][1] for layer in layers)
    for layer in layers:
        c, h, _ = layer['shape']
        layer['w'] = 0.25 + 0.12 * np.log2(c)
        layer['h'] = 0.8 + 4.2 * h / max_hw

    gap = 1.3  # horizontal space between boxes, for the arrows and their labels
    x = 0.0
    for layer in layers:
        layer['x0'] = x
        x += layer['w'] + gap
    total_w = x - gap
    max_h = max(layer['h'] for layer in layers)

    fig, ax = plt.subplots(figsize=(16, 5.5))

    for i, layer in enumerate(layers):
        # the box (a stack of feature maps)
        ax.add_patch(Rectangle((layer['x0'], -layer['h'] / 2), layer['w'], layer['h'],
                               facecolor=colors[layer['role']], edgecolor='black', linewidth=0.8))
        # its shape below it; the first and last boxes are also named
        c, h, w = layer['shape']
        box_label = f'{c}×{h}×{w}'
        if i == 0:
            box_label = f'input\n{box_label}'
        elif i == len(layers) - 1:
            box_label = f'reconstruction\n{box_label}'
        ax.text(layer['x0'] + layer['w'] / 2, -max_h / 2 - 0.3, box_label,
                ha='center', va='top', fontsize=8)
        # the arrow from the previous box is the layer: its name above, its operation below
        if i > 0:
            prev = layers[i - 1]
            x_start = prev['x0'] + prev['w']
            x_end = layer['x0']
            x_mid = (x_start + x_end) / 2
            ax.annotate('', xy=(x_end - 0.05, 0), xytext=(x_start + 0.05, 0),
                        arrowprops=dict(arrowstyle='->', lw=1))
            ax.text(x_mid, 0.12, layer['name'], ha='center', va='bottom',
                    fontsize=7.5, fontweight='bold')
            ax.text(x_mid, -0.12, layer['op'], ha='center', va='top', fontsize=6.5)

    # brackets over the encoder, bottleneck and decoder; each spans its layers
    # (arrows) and their output boxes, i.e. from the right edge of the box before
    # the group's first layer to the right edge of its last output box
    y_bracket = max_h / 2 + 0.35
    inset = 0.1  # keep neighbouring brackets from touching
    for role, label in [('enc', 'Encoder'), ('latent', 'Bottleneck\n(latent)'), ('dec', 'Decoder')]:
        idxs = [i for i, layer in enumerate(layers) if layer['role'] == role]
        before = layers[idxs[0] - 1]
        last = layers[idxs[-1]]
        x0 = before['x0'] + before['w'] + inset
        x1 = last['x0'] + last['w'] - inset
        ax.plot([x0, x0, x1, x1], [y_bracket - 0.12, y_bracket, y_bracket, y_bracket - 0.12],
                color=colors[role], lw=1.5)
        ax.text((x0 + x1) / 2, y_bracket + 0.1, label, ha='center', va='bottom',
                fontsize=10, color=colors[role], fontweight='bold')

    n_params = sum(p.numel() for p in model.parameters())
    ax.set_title(f'{model.__class__.__name__}: convolutional autoencoder (no skip connections), '
                 f'{n_params:,} parameters', fontsize=11)
    ax.text(total_w / 2, -max_h / 2 - 1.3,
            'Arrows: layers; boxes: passed feature maps; dims: channels × height × width.',
            ha='center', va='top', fontsize=8, style='italic', color='dimgray')

    ax.set_xlim(-0.5, total_w + 0.5)
    ax.set_ylim(-max_h / 2 - 2.0, max_h / 2 + 1.2)
    ax.set_aspect('equal')
    ax.axis('off')

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_loss_curves(loss_history, loss_name, out_path):
    '''
    Plot the training loss against epoch, one line per learning rate. Each point
    is the mean loss over all batches in that epoch.

    INPUTS:
    - loss_history (dict): {learning rate: list of per-epoch mean training losses}
    - loss_name (str): Name of the loss (for the axis label), e.g. 'L1'
    - out_path (str or Path): Where to save the image

    OUTPUTS:
    - None (the figure is written to out_path)
    '''

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, (learning_rate, losses) in enumerate(loss_history.items()):
        epochs = np.arange(1, len(losses) + 1)
        ax.plot(epochs, losses, color=SERIES_COLORS[k % len(SERIES_COLORS)], lw=2,
                label=f'learning rate {learning_rate:.0e}')

    ax.set_yscale('log')
    ax.set_xlabel('epoch')
    ax.set_ylabel(f'training {loss_name} loss (mean per epoch)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, which='major', color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)
    if len(loss_history) > 1:
        ax.legend(frameon=False, fontsize=8)
        title = 'Training loss vs. epoch'
    else:
        title = f'Training loss vs. epoch (learning rate {next(iter(loss_history)):.0e})'
    ax.set_title(f'{title}\nlower is better; a curve that has flattened out has stopped improving',
                 fontsize=10)

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagnostic 1: update-to-weight ratio (is the learning rate sensible?)
# ---------------------------------------------------------------------------

def snapshot_weights(model):
    '''
    Copy the current weights of each top-level layer, so the size of the next
    training step can be measured.

    INPUTS:
    - model (nn.Module): The model

    OUTPUTS:
    - snapshot (dict): {layer name: list of weight tensors (copies)}
    '''

    return {name: [p.detach().clone() for p in module.parameters()]
            for name, module in model.named_children()}


def update_to_weight_ratios(model, snapshot):
    '''
    For each top-level layer, measure how much its weights changed in the last
    training step, relative to how big the weights are:

        ratio = size of the change / size of the weights   (sizes = Euclidean norms)

    A ratio of about 1e-3 is a common rule of thumb for a healthy learning rate.

    INPUTS:
    - model (nn.Module): The model, after the optimizer step
    - snapshot (dict): The weights from before the step, from snapshot_weights()

    OUTPUTS:
    - ratios (dict): {layer name: ratio}
    '''

    ratios = {}
    for name, module in model.named_children():
        before = snapshot[name]
        change_sq = sum(((p.detach() - b) ** 2).sum().item() for p, b in zip(module.parameters(), before))
        weight_sq = sum((b ** 2).sum().item() for b in before)
        ratios[name] = np.sqrt(change_sq) / (np.sqrt(weight_sq) + 1e-12)
    return ratios


def update_ratio_verdict(ratio):
    '''
    Plain-language reading of an update-to-weight ratio.

    INPUTS:
    - ratio (float): The update-to-weight ratio

    OUTPUTS:
    - verdict (str)
    '''

    if ratio < 1e-4:
        return 'TOO SMALL: this layer is barely learning (learning rate may be too low)'
    if ratio > 1e-2:
        return 'TOO LARGE: the steps may be overshooting (learning rate may be too high)'
    return 'OK'


def plot_update_ratios(ratio_history, learning_rate, out_path):
    '''
    Heatmap of the update-to-weight ratio for each layer (rows) and epoch
    (columns). White is the healthy value of about 1e-3; blue means the layer
    is learning too slowly, red means its steps are too big.

    INPUTS:
    - ratio_history (dict): {layer name: list of per-epoch mean ratios}
    - learning_rate (float): The learning rate (for the title)
    - out_path (str or Path): Where to save the image

    OUTPUTS:
    - None (the figure is written to out_path)
    '''

    names = list(ratio_history)
    log_ratios = np.log10(np.array([ratio_history[name] for name in names]) + 1e-12)
    n_epochs = log_ratios.shape[1]

    fig, ax = plt.subplots(figsize=(10, 0.35 * len(names) + 2))
    # colour scale centred on 1e-3 (log10 = -3), so white = healthy
    im = ax.imshow(log_ratios, aspect='auto', cmap='RdBu_r', vmin=-5, vmax=-1,
                   interpolation='nearest', extent=[0.5, n_epochs + 0.5, len(names) - 0.5, -0.5])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('epoch')
    ax.set_ylabel('layer')

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_ticks([-5, -4, -3, -2, -1])
    cbar.set_ticklabels(['1e-5', '1e-4', '1e-3 (healthy)', '1e-2', '1e-1'])
    cbar.set_label('weight change per step / weight size')

    ax.set_title(f'Update-to-weight ratio per layer (learning rate {learning_rate:.0e})\n'
                 'white = healthy; blue = learning too slowly; red = steps too big', fontsize=10)

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagnostic 2: activation health (how many channels does each layer really use?)
# ---------------------------------------------------------------------------

def activation_health(model, images):
    '''
    For each layer, count how many of its channels are really being used.

    - Dead channels: channels that output zero for every pixel of every image.
    - Effective rank (participation ratio): roughly, the number of channels that
      carry independent information. A dead channel adds nothing to it, and nor
      does a channel that just copies another. If it is much smaller than the
      number of channels, the layer is wider than it needs to be.

    INPUTS:
    - model (nn.Module): The trained model
    - images (tensor): Images to pass through, shape (n_images, channels, H, W)

    OUTPUTS:
    - results (list of dict): One entry per layer, with keys 'name', 'channels',
        'effective_rank', 'dead', 'n_samples'
    '''

    # record what each top-level layer outputs
    activations = {}
    hooks = []
    for name, module in model.named_children():
        def hook(_module, _inputs, output, name=name):
            activations[name] = output.detach().cpu()
        hooks.append(module.register_forward_hook(hook))

    model.eval()
    try:
        with torch.no_grad():
            model(images)
    finally:
        for h in hooks:
            h.remove()

    results = []
    for name, act in activations.items():
        n_channels = act.shape[1]
        if n_channels == 1:
            continue  # the 1-channel output layer has nothing to compare

        # one row per (image, pixel), one column per channel
        samples = act.permute(0, 2, 3, 1).reshape(-1, n_channels).double()

        dead = int((samples.max(dim=0).values <= 0).sum())

        # participation ratio of the channel covariance eigenvalues:
        # (sum of eigenvalues)^2 / sum of (eigenvalues^2)
        centred = samples - samples.mean(dim=0)
        covariance = centred.T @ centred / max(samples.shape[0] - 1, 1)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp(min=0)
        if eigenvalues.sum() > 0:
            effective_rank = float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())
        else:
            effective_rank = 0.0

        results.append({'name': name, 'channels': n_channels, 'effective_rank': effective_rank,
                        'dead': dead, 'n_samples': samples.shape[0]})

    return results


def plot_activation_health(results, learning_rate, out_path):
    '''
    Bar chart, per layer, of the channels available (gray) and the channels
    effectively in use (blue, the effective rank).

    INPUTS:
    - results (list of dict): Output of activation_health()
    - learning_rate (float): The learning rate (for the title)
    - out_path (str or Path): Where to save the image

    OUTPUTS:
    - None (the figure is written to out_path)
    '''

    names = [r['name'] for r in results]
    channels = np.array([r['channels'] for r in results])
    effective = np.array([r['effective_rank'] for r in results])
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x, channels, width=0.7, color=COLOR_GRAY, label='channels available')
    ax.bar(x, effective, width=0.5, color=COLOR_BLUE, label='channels effectively in use (effective rank)')
    for xi, c, e in zip(x, channels, effective):
        ax.text(xi, c * 1.08, f'{100 * e / c:.0f}%', ha='center', va='bottom',
                fontsize=8, color=COLOR_TEXT_SECONDARY)

    ax.set_yscale('log')
    ax.set_ylim(top=channels.max() * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel('layer')
    ax.set_ylabel('number of channels')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', frameon=False, fontsize=8)
    ax.set_title(f'Activation health (learning rate {learning_rate:.0e})\n'
                 'percentage = share of channels effectively in use; a low share means '
                 'the layer is wider than it needs to be', fontsize=10)

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagnostic 3: radial power spectrum of the residuals (which scales are wrong?)
# ---------------------------------------------------------------------------

def radial_power_spectrum(images):
    '''
    Average power spectrum of a set of 2D images, averaged over rings of equal
    spatial frequency (so it becomes a 1D curve: power vs. frequency).

    INPUTS:
    - images (array): Shape (n_images, H, W)

    OUTPUTS:
    - frequencies (array): Centre of each frequency ring, in cycles per pixel (0 to 0.5)
    - power (array): Mean power in each ring
    '''

    n_y, n_x = images.shape[-2:]
    power_2d = np.mean(np.abs(np.fft.fftshift(np.fft.fft2(images), axes=(-2, -1))) ** 2, axis=0)

    fy = np.fft.fftshift(np.fft.fftfreq(n_y))
    fx = np.fft.fftshift(np.fft.fftfreq(n_x))
    radius = np.hypot(*np.meshgrid(fx, fy))

    # rings one frequency step wide, out to 0.5 cycles/pixel (the finest scale an image can hold)
    edges = np.arange(0, 0.5 + 1 / n_y, 1 / n_y)
    ring = np.digitize(radius.ravel(), edges) - 1
    keep = ring < len(edges) - 1
    total = np.bincount(ring[keep], weights=power_2d.ravel()[keep], minlength=len(edges) - 1)
    count = np.bincount(ring[keep], minlength=len(edges) - 1)

    frequencies = (edges[:-1] + edges[1:]) / 2
    return frequencies, total / np.maximum(count, 1)


def plot_residual_spectrum(frequencies, image_power, residual_power, learning_rate, out_path):
    '''
    Plot the power spectrum of the original images and of the residuals
    (reconstruction - original) on the same axes.

    INPUTS:
    - frequencies (array): Spatial frequencies, cycles per pixel
    - image_power (array): Power spectrum of the original images
    - residual_power (array): Power spectrum of the residuals
    - learning_rate (float): The learning rate (for the title)
    - out_path (str or Path): Where to save the image

    OUTPUTS:
    - None (the figure is written to out_path)
    '''

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(frequencies, image_power, color=COLOR_BLUE, lw=2, label='original images')
    ax.semilogy(frequencies, residual_power, color=COLOR_ORANGE, lw=2, label='residuals (reconstruction − original)')
    ax.axvline(0.5, color=COLOR_TEXT_SECONDARY, lw=1, ls='--')
    ax.text(0.49, ax.get_ylim()[1], 'finest possible scale\n(checkerboard artifacts show up here)',
            ha='right', va='top', fontsize=7, color=COLOR_TEXT_SECONDARY)

    ax.set_xlabel('spatial frequency (cycles per pixel)   ← large scales  |  fine detail →')
    ax.set_ylabel('power')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower left', frameon=False, fontsize=8)
    ax.set_title(f'Which scales does the reconstruction get wrong? (learning rate {learning_rate:.0e})\n'
                 'where the orange curve comes close to the blue one, the model is missing detail at that scale',
                 fontsize=10)

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# which config file to use: given on the command line, or by default the one next to this script
arg_parser = argparse.ArgumentParser(description='Train and test the Fizeau autoencoder.')
arg_parser.add_argument('config', nargs='?', type=Path,
                        default=Path(__file__).resolve().parent / 'benchmarking_config.ini',
                        help='Path of the .ini config file (default: benchmarking_config.ini next to this script)')
args = arg_parser.parse_args()
config_path = args.config.resolve()

log_file = setup_logging(log_dir=Path(__file__).resolve().parent / 'logs')
logging.info('--------------------------------')
logging.info('Starting autoencoder benchmarking run')
logging.info(f'Log file: {os.path.abspath(log_file)}')
logging.info(f'Python {platform.python_version()}, torch {torch.__version__}, numpy {np.__version__}')

# read in the run settings from the config file
logging.info(f'Reading config file: {config_path}')
config = load_config(config_path)

# data
simulated_images_varied_OPD = Path(config['data']['input_dir'])  # where is the input data?
out_root = Path(config['data']['output_dir'])  # where should the reconstructed images go?
fyi_plot_dir = Path(config['data']['fyi_plot_dir'])  # where should FYI plots made during training go?
N = config['data']['N']
training_frac = config['data']['training_frac']
n_training = int(N*training_frac)
log_scaling = config['data']['log_scaling']

# training
learning_rates = np.array(config['training']['learning_rates'], dtype=float)
layer_lrs = config['layer_lrs']
batch_size = config['training']['batch_size']
training_epochs = config['training']['training_epochs']
optimizer_name = config['training']['optimizer']
weight_decay = config['training']['weight_decay']
loss_name = config['training']['loss']
if config['training']['device'] == 'auto':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
else:
    device = torch.device(config['training']['device'])

# model
model_kwargs = dict(config['model'])

# diagnostics
do_update_ratio = config['diagnostics']['update_ratio']
do_activation_rank = config['diagnostics']['activation_rank']
do_residual_spectrum = config['diagnostics']['residual_spectrum']

logging.info('Config:')
for section, values in config.items():
    logging.info(f'  [{section}]')
    for key, value in values.items():
        logging.info(f'    - {key}: {value}')
logging.info('Derived values:')
logging.info(f'  - n_training: {n_training}')
logging.info(f'  - n_test: {N - n_training}')
logging.info(f'  - device in use: {device}')

logging.info('Finished reading in the config values.')

for directory in (simulated_images_varied_OPD, out_root, fyi_plot_dir):
    if not directory.is_dir():
        directory.mkdir(parents=True)
        logging.info(f'Created directory {directory}')

data = Path(simulated_images_varied_OPD)

data = sorted(data.glob("*.fits"))

# load the dataset, and (optionally) scale logarithmically
dataset = FizeauDataset(data, log=log_scaling)
logging.info(f'Found {len(dataset)} FITS frames in {simulated_images_varied_OPD}')
if len(dataset) < N:
    logging.warning(f'Only {len(dataset)} frames found, but N = {N} are requested')

idxs = np.arange(0, N)
np.random.shuffle(idxs)

# define which frames to use for training and testing
train_idxs = idxs[:n_training]
test_idxs = idxs[n_training:]
logging.info(f'Training on {len(train_idxs)} frames, testing on {len(test_idxs)} frames')
logging.info(f'Test frame indices: {sorted(test_idxs.tolist())}')

train_dataset = Subset(dataset, train_idxs)
test_dataset = Subset(dataset, test_idxs)

# batch size: number of images to pass through the network at once; these get shuffled if shuffle=True
train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
# test loader does not call backward or optimizer step; batch size only decides how many images are stacked for 1 forward pass
# batch_size=1 makes each image its own tensor
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

example_frame = dataset[0][0].numpy().squeeze()
logging.info(f'Example frame shape: {example_frame.shape}, '
             f'value range after scaling: [{example_frame.min():.3f}, {example_frame.max():.3f}]')

# state the architecture once (the same architecture is trained for every learning rate)
model_input_shape = (1, model_kwargs['in_channels'], *example_frame.shape)
log_model_architecture(autoenc(**model_kwargs), input_shape=model_input_shape)

# FYI diagram of the architecture
architecture_plot = fyi_plot_dir / 'autoencoder_architecture.png'
plot_model_architecture(autoenc(**model_kwargs), input_shape=model_input_shape, out_path=architecture_plot)
logging.info(f'Saved FYI architecture diagram to {architecture_plot}')

# loss, as chosen in the config file (default L1 = mean absolute error, OK for 2D image)
loss_class, loss_description = LOSSES[loss_name]
loss = loss_class()
logging.info(f'Loss: {loss_description}')
logging.info(f'Optimizer: {optimizer_name} (weight_decay={weight_decay})')

n_batches_per_epoch = len(train_loader)
loss_lr = np.zeros((len(learning_rates), n_batches_per_epoch*training_epochs))
models = []
# mean training loss per epoch, for each learning rate (for the loss-curve plot)
loss_history = {}
loss_plot = fyi_plot_dir / 'loss_vs_epoch.png'

logging.info('Finished setup; starting training.')

# for i, learning_rate in enumerate([learning_rates[2]]):
for i, learning_rate in enumerate(learning_rates):

    time_0 = time.time()

    logging.info('--------------------------------')
    logging.info(f'Training with learning rate {learning_rate:.0e} '
                 f'({i + 1}/{len(learning_rates)})')
    model = autoenc(**model_kwargs)

    groups = [{'params': module.parameters(), 'lr': float(layer_lrs.get(name, learning_rate))}
          for name, module in model.named_children()]
    #optimizer = OPTIMIZERS[optimizer_name](model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    optimizer = OPTIMIZERS[optimizer_name](groups, lr=learning_rate, weight_decay=weight_decay)

    loss_per_epoch = []
    loss_history[learning_rate] = []
    # diagnostic 1: mean update-to-weight ratio of each layer, per epoch
    ratio_history = {name: [] for name, _ in model.named_children()}

    for epoch in range(training_epochs):
        epoch_losses = []
        epoch_ratios = {name: [] for name in ratio_history}
        for batch_index, (data, _) in enumerate(tqdm(iter(train_loader), desc=f'lr={learning_rate:.0e} epoch {epoch + 1}/{training_epochs}', leave=False)):
            # Move data and targets to the device (GPU/CPU)
            data = data.to(device)

            # Forward pass: compute the model output
            latent, reconstructed, _ = model(data)
            loss_ = loss(reconstructed, data)
            loss_per_epoch.append(loss_.detach().numpy())
            epoch_losses.append(float(loss_.detach()))

            # Backward pass: compute the gradients
            optimizer.zero_grad()
            loss_.backward()

            # Optimization step: update the model parameters
            if do_update_ratio:
                weights_before = snapshot_weights(model)
            optimizer.step()
            if do_update_ratio:
                for name, ratio in update_to_weight_ratios(model, weights_before).items():
                    epoch_ratios[name].append(ratio)

        loss_history[learning_rate].append(np.mean(epoch_losses))
        logging.info(f'  lr={learning_rate:.0e} | epoch [{epoch + 1}/{training_epochs}] | '
                     f'mean {loss_name} loss: {np.mean(epoch_losses):.6f}')
        if do_update_ratio:
            for name in ratio_history:
                ratio_history[name].append(np.mean(epoch_ratios[name]))

    loss_lr[i, :] = np.array(loss_per_epoch)
    models.append(model)

    time_1 = time.time()

    time_diff_train = time_1 - time_0
    logging.info(f'Final-epoch mean {loss_name} loss with learning rate {learning_rate:.0e}: {np.mean(epoch_losses):.6f}')
    logging.info(f'Elapsed time to train with learning rate {learning_rate:.0e}: {time_diff_train:.2f} seconds')

    # loss curve: redrawn after each learning rate, so it shows progress so far
    plot_loss_curves(loss_history, loss_name, loss_plot)
    logging.info(f'Saved loss-vs-epoch plot to {loss_plot}')

    if do_update_ratio:
        logging.info(f'DIAGNOSTIC (update-to-weight ratio, lr={learning_rate:.0e}): '
                     'weight change per step / weight size, final epoch (healthy: about 1e-3)')
        for name, history in ratio_history.items():
            logging.info(f'  {name:<12} {history[-1]:.1e}  {update_ratio_verdict(history[-1])}')
        ratio_plot = fyi_plot_dir / f'diag_update_ratio_lr_{learning_rate:.0e}_mixed_lrs.png'
        plot_update_ratios(ratio_history, learning_rate, ratio_plot)
        logging.info(f'  Saved plot to {ratio_plot}')

logging.info('--------------------------------')
logging.info('Starting testing: writing original/reconstructed frame pairs to FITS')

subset = test_loader.dataset

for learning_rate, model in zip(learning_rates, models):

    time_0 = time.time()

    model.eval()
    lr_dir = out_root / f"lr_{learning_rate:.0e}_mixed_lrs"
    if not lr_dir.is_dir():
        lr_dir.mkdir(parents=True)

    test_losses = []
    test_originals = []  # kept for the residual-spectrum diagnostic
    test_reconstructions = []
    with torch.no_grad():
        for i, test_data in enumerate(subset):
            test_img, opd = test_data
            test_img = torch.unsqueeze(test_img, dim=0) #image needs to have shape (1, 1, H, W)
            latent, reconstructed, layer_reps = model(test_img)
            test_losses.append(float(loss(reconstructed, test_img)))
            test_originals.append(test_img.detach().numpy()[0])
            test_reconstructions.append(reconstructed.detach().numpy()[0])

            src = Path(subset.dataset.files[subset.indices[i]])
            hdr = fits.Header()
            hdr["OPD"] = float(opd)
            hdr["LR"] = float(learning_rate)
            hdr["SOURCE"] = src.name

            fits.writeto(lr_dir / f"{src.stem}_original.fits", test_img.detach().numpy()[0], hdr, overwrite=True)
            fits.writeto(lr_dir / f"{src.stem}_reconstructed.fits", reconstructed.detach().numpy()[0], hdr, overwrite=True)

    logging.info(f'Test {loss_name} loss with learning rate {learning_rate:.0e}: '
                 f'mean {np.mean(test_losses):.6f}, std {np.std(test_losses):.6f}, '
                 f'min {np.min(test_losses):.6f}, max {np.max(test_losses):.6f}')
    logging.info(f"Wrote {len(subset)} frame pairs to {lr_dir}")

    time_1 = time.time()
    time_diff_test = time_1 - time_0
    logging.info(f"Elapsed time to test with learning rate {learning_rate:.0e}: {time_diff_test:.2f} seconds")

    if do_activation_rank:
        # use all N frames: this checks how the layers behave, not how well the model generalizes
        all_images = torch.stack([dataset[j][0] for j in range(N)])
        health = activation_health(model, all_images)
        logging.info(f'DIAGNOSTIC (activation health, lr={learning_rate:.0e}): '
                     f'channels effectively in use, measured on all {N} frames')
        for r in health:
            share = r['effective_rank'] / r['channels']
            note = ''
            if r['dead'] > 0:
                note += f"  {r['dead']} dead channel(s)."
            if share < 0.1:
                note += '  Under 10% in use: this layer could probably be narrower.'
            if r['n_samples'] < r['channels']:
                note += (f"  (Only {r['n_samples']} samples for {r['channels']} channels, "
                         'so the effective rank cannot exceed the sample count.)')
            logging.info(f"  {r['name']:<12} {r['effective_rank']:7.1f} of {r['channels']:>4} "
                         f"channels ({100 * share:4.1f}%).{note}")
        health_plot = fyi_plot_dir / f'diag_activation_health_lr_{learning_rate:.0e}_mixed_lrs.png'
        plot_activation_health(health, learning_rate, health_plot)
        logging.info(f'  Saved plot to {health_plot}')

    if do_residual_spectrum:
        originals = np.array(test_originals)
        residuals = np.array(test_reconstructions) - originals
        frequencies, image_power = radial_power_spectrum(originals)
        _, residual_power = radial_power_spectrum(residuals)
        logging.info(f'DIAGNOSTIC (residual power spectrum, lr={learning_rate:.0e}): '
                     'residual power / image power, by scale, on the test frames '
                     '(near 0 = reproduced well; near 1 or above = missed)')
        for band, (f_lo, f_hi) in {'large scales (< 1/6 cycles/pixel)': (0, 1 / 6),
                                   'medium scales': (1 / 6, 1 / 3),
                                   'fine detail (> 1/3 cycles/pixel)': (1 / 3, 0.51)}.items():
            in_band = (frequencies >= f_lo) & (frequencies < f_hi)
            ratio = residual_power[in_band].sum() / (image_power[in_band].sum() + 1e-30)
            logging.info(f'  {band:<36} {ratio:.3f}')
        spectrum_plot = fyi_plot_dir / f'diag_residual_spectrum_lr_{learning_rate:.0e}_mixed_lrs.png'
        plot_residual_spectrum(frequencies, image_power, residual_power, learning_rate, spectrum_plot)
        logging.info(f'  Saved plot to {spectrum_plot}')

fig, ax = plt.subplots(len(subset), 3)
fig.set_figheight(60)
fig.set_figwidth(7.5)

'''
model = models[-1]
model.eval()
with torch.no_grad():
    for i, test_data in enumerate(subset):
        test_img = test_data[0]
        latent, reconstructed, layer_reps = model(test_img)


        ax[i, 0].imshow(reconstructed.detach().numpy()[0, :, :])
        ax[i, 1].imshow(test_img.detach().numpy()[0, :, :])
        ax[i, 2].imshow(latent.detach().numpy()[0, :, :])
        ax[i, 0].set_title("reconstructed")
        ax[i, 1].set_title("original")
        ax[i, 2].set_title("latent representation")
'''

logging.info('--------------------------------')
logging.info(f'Job done! Check the log file at {os.path.abspath(log_file)}')
