import numpy as np
import matplotlib.pyplot as plt



def snapshot_weights(model):
    '''
    Copy the current weights of each top-level layer, so the size of the next
    training step can be measured.

    INPUTS:
    - model (nn.Module): The model

    OUTPUTS:
    - snapshot (dict): {layer name: list of weight tensors (copies)}
    '''

    return {name: [p.detach().clone() for p in module.parameters()] for name, module in model.named_children()}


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
