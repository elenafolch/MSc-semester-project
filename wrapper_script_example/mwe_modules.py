import glob
import itertools
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, Subset

import matplotlib.pyplot as plt
from pathlib import Path
# let Python find modules_autoencoder.py (for FizeauDataset)
sys.path.insert(0, r"C:\Users\Elena\OneDrive - ETH Zurich\Dokumente\HS26\MSc semester project\model_diagnostcs")
from modules_autoencoder import FizeauDataset

CONFIG_PATH = Path(r"C:\Users\Elena\OneDrive - ETH Zurich\Dokumente\HS26\MSc semester project\wrapper_script_example\mwe_config.json")


def read_config(config_path):
    """
    Read the config file, and make a list with one dictionary of parameters per job.
    """
    with open(config_path, "r") as f:
        config = json.load(f)

    sweep = config["grid"]
    names = list(sweep.keys())          # e.g. ["learning_rate", "batch_size", "epochs"]
    value_lists = list(sweep.values())  # e.g. [[0.01, 0.001], [10, 20], [5]]

    # itertools.product gives every combination of values, one from each list:
    # (0.01, 10, 5), (0.01, 20, 5), (0.001, 10, 5), (0.001, 20, 5)
    jobs = []
    for combination in itertools.product(*value_lists):
        job_params = {}
        for name, value in zip(names, combination):
            job_params[name] = value
        jobs.append(job_params)

    return config, jobs


class SmallAutoencoder(nn.Module):
    def __init__(self, layer_channels):
        super().__init__()
        channels_1 = layer_channels[0]
        channels_2 = layer_channels[1]

        # encoder: (1, 60, 60) -> (channels_1, 30, 30) -> (channels_2, 15, 15)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels_1, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels_1, channels_2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        # decoder: (channels_2, 15, 15) -> (channels_1, 30, 30) -> (1, 60, 60)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(channels_2, channels_1, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(channels_1, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),   # output between 0 and 1, like the input images
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return latent, reconstructed

def run_job(job_id, params, config):

    # each job gets its own folder, e.g. sweep_results/job_000
    job_dir = os.path.join(config["fixed"]["out_root"], "job_" + str(job_id).zfill(3))
    os.makedirs(job_dir, exist_ok=True)

    device = torch.device("cpu")

    # read in the data
    files = sorted(glob.glob(os.path.join(config["fixed"]["data_glob"], "*.fits")))
    dataset = FizeauDataset(files, log=True)

    # split into training and test frames
    # (fixed seed, so that every job gets the same split and the jobs are comparable)
    n_frames = len(dataset)
    n_train = int(n_frames * config["fixed"]["training_frac"])
    rng = np.random.default_rng(0)
    shuffled_idxs = rng.permutation(n_frames)
    train_idxs = shuffled_idxs[:n_train]
    test_idxs = shuffled_idxs[n_train:]

    train_loader = DataLoader(Subset(dataset, train_idxs), batch_size=params["batch_size"], shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_idxs), batch_size=1)

    # set up the model
    torch.manual_seed(0)
    model = SmallAutoencoder(params["layer_channels"]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=1e-2)
    loss_fn = nn.L1Loss()

    # train
    train_loss = []
    for epoch in range(config["fixed"]["epochs"]):
        model.train()
        for batch, opd in train_loader:
            batch = batch.to(device)
            latent, reconstructed = model(batch)
            loss = loss_fn(reconstructed, batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())

    # evaluate on the held-out frames
    model.eval()
    test_losses = []
    with torch.no_grad():
        for img, opd in test_loader:
            img = img.to(device)
            latent, reconstructed = model(img)
            test_losses.append(loss_fn(reconstructed, img).item())
    test_loss = float(np.mean(test_losses))

    # save this job's results

    result = {
        "job_id": job_id,
        "learning_rate": params["lr"],
        "batch_size": params["batch_size"],
        "epochs": config["fixed"]["epochs"],
        "layer_channels": params["layer_channels"],
        "n_params": sum(p.numel() for p in model.parameters()),
        "final_train_loss": train_loss[-1],
        "test_loss": test_loss,
    }
    # .npy file saves training loss curve (which is just an array)
    np.save(os.path.join(job_dir, "train_loss.npy"), np.array(train_loss))
    # .pt file saves the model weights (torch has a weird format, so it needs its own file)
    torch.save(model.state_dict(), os.path.join(job_dir, "model.pt")) 
    # .json file saves a dictionary with a set of numbers about the results
    with open(os.path.join(job_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    return result