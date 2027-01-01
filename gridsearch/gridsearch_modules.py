import glob
import itertools
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from astropy.io import fits
import logging
from tqdm import tqdm

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

import matplotlib.pyplot as plt
from pathlib import Path

from gridsearchable_model import FizeauDataset, modelo
from diagnostic_modules import snapshot_weights, update_to_weight_ratios, update_ratio_verdict, plot_update_ratios, radial_power_spectrum, plot_residual_spectrum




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

def run_job(job_id, params, config):
    logging.basicConfig(level=logging.INFO, force=True)
    # each job gets its own folder, e.g. sweep_results/job_000
    job_dir = Path(config["fixed"]["out_root"]) / f"job_{job_id:03d}"
    reconstruction_dir = job_dir / f"reconstructions_job{job_id}"
    plot_dir = Path(config["fixed"]["out_root"]) / "plots" / f"job{job_id}"
    job_dir.mkdir(parents=True, exist_ok=True)
    reconstruction_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")

    # read in the data
    files = sorted(glob.glob(os.path.join(config["fixed"]["data_glob"], "*.fits")))
    dataset = FizeauDataset(files, log=True)
    clean_files = sorted(glob.glob(os.path.join(config["fixed"]["clean_images"], "*.fits")))
    clean_dataset = FizeauDataset(clean_files, log=True)

    # split into training and test frames
    # (fixed seed, so that every job gets the same split and the jobs are comparable)
    n_frames = len(dataset)
    n_train = int(n_frames * config["fixed"]["training_frac"])
    rng = np.random.default_rng(0)
    shuffled_idxs = rng.permutation(n_frames)
    train_idxs = shuffled_idxs[:n_train]
    test_idxs = shuffled_idxs[n_train:]
    batch_size = int(n_train * params["batch_part"])

    train_loader = DataLoader(Subset(dataset, train_idxs), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_idxs), batch_size=1)
    clean_loader = DataLoader(clean_dataset, batch_size=1)

    # set up the model
    torch.manual_seed(0)
    model = modelo(in_channels=1, in_height=60, encoder_layers=params["encoder_layers"], 
                   layer_channels=params["layer_channels"]).to(device)
    
    layer_lrs = {"e0": params["e0_learning_rates"], "output": params["output_learning_rates"]}
    groups = [{'params': module.parameters(), 'lr': float(layer_lrs.get(name, params["learning_rates"]))}
              for name, module in model.named_children()]
    
    optimizer = optim.AdamW(groups, lr=params["learning_rates"], weight_decay=params["weight_decay"])

    ratio_history = {name: [] for name, _ in model.named_children()}
    loss_fn = nn.L1Loss()

    # train
    train_loss = []
    
    for epoch in range(config["fixed"]["epochs"]):
        logging.info(f"started training epoch {epoch}")
        model.train()

        epoch_ratios = {name: [] for name in ratio_history}

        for batch, _, _, _ in train_loader:
            batch = batch.to(device)
            reconstructed, _, _ = model(batch)
            """target_img, _, _, _ = clean_loader.dataset[0]
            target_img = torch.unsqueeze(target_img, dim=0)
            target_img = target_img.expand_as(reconstructed)"""
            loss = loss_fn(reconstructed, batch)

            optimizer.zero_grad()
            loss.backward()
            weights_before = snapshot_weights(model)
            optimizer.step()

            for name, ratio in update_to_weight_ratios(model, weights_before).items():
                                epoch_ratios[name].append(ratio)

            train_loss.append(loss.item())

        for name in ratio_history:
                        ratio_history[name].append(np.mean(epoch_ratios[name]))


    logging.info(f'DIAGNOSTIC (update-to-weight ratio, lr={params["learning_rates"]:.0e}): '
                        'weight change per step / weight size, final epoch (healthy: about 1e-3)')
    for name, history in ratio_history.items():
        logging.info(f'  {name:<12} {history[-1]:.1e}  {update_ratio_verdict(history[-1])}')
    ratio_plot = plot_dir / f'diag_update_ratio_lr_{job_id:.0e}.png'
    plot_update_ratios(ratio_history, params["learning_rates"], ratio_plot)
    logging.info(f'  Saved plot to {ratio_plot}')

    logging.info('--------------------------------')
    logging.info('Starting testing: writing original/reconstructed frame pairs to FITS')

    # evaluate on the held-out frames
    model.eval()
    test_losses = []
    test_originals = []
    test_reconstructions = []
    with torch.no_grad():
        for i, testdata in enumerate(test_loader.dataset):
            img, opd, tip, tilt = testdata
            img = torch.unsqueeze(img, dim=0)
            img = img.to(device)
            reconstructed, bottleneck, latent_reps = model(img)
            """target_img, _, _, _ = clean_loader.dataset[0]
            target_img = target_img.expand_as(reconstructed)"""
            test_losses.append(loss_fn(reconstructed, img).item())
            test_originals.append(img.detach().numpy()[0])
            test_reconstructions.append(reconstructed.detach().numpy()[0])

            hdr = fits.Header()
            hdr["OPD"] = float(opd)
            hdr["TIP"] = float(tip)
            hdr["TILT"] = float(tilt)
            
    
            fits.writeto(reconstruction_dir / f"{i}_original.fits", img.detach().numpy()[0], hdr, overwrite=True)
            fits.writeto(reconstruction_dir / f"{i}_reconstructed.fits", reconstructed.detach().numpy()[0], hdr, overwrite=True)


    originals = np.array(test_originals)
    residuals = np.array(test_reconstructions) - originals
    frequencies, image_power = radial_power_spectrum(originals)
    _, residual_power = radial_power_spectrum(residuals)
    logging.info(f'DIAGNOSTIC (residual power spectrum, lr={params["learning_rates"]:.0e}): '
                    'residual power / image power, by scale, on the test frames '
                    '(near 0 = reproduced well; near 1 or above = missed)')
    for band, (f_lo, f_hi) in {'large scales (< 1/6 cycles/pixel)': (0, 1 / 6),
                                'medium scales': (1 / 6, 1 / 3),
                                'fine detail (> 1/3 cycles/pixel)': (1 / 3, 0.51)}.items():
        in_band = (frequencies >= f_lo) & (frequencies < f_hi)
        ratio = residual_power[in_band].sum() / (image_power[in_band].sum() + 1e-30)
        logging.info(f'  {band:<36} {ratio:.3f}')
    spectrum_plot = plot_dir / f'diag_residual_spectrum_lr_{params["learning_rates"]:.0e}_mixed_lrs.png'
    plot_residual_spectrum(frequencies, image_power, residual_power, params["learning_rates"], spectrum_plot)
    logging.info(f'  Saved plot to {spectrum_plot}')
            

    print(f"wrote {len(test_loader.dataset)} frame pairs to {reconstruction_dir}")


    test_loss = float(np.mean(test_losses))

    # save this job's results

    result = {
        "job_id": job_id,
        "learning_rate": params["learning_rates"],
        "e0_learning_rate": params["e0_learning_rates"],
        "output_learning_rate": params["output_learning_rates"],
        "weight_decay": params["weight_decay"],
        "batch_part": params["batch_part"],
        "epochs": config["fixed"]["epochs"],
        "encoder_layers": params["encoder_layers"],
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



def submit_jobs(config, jobs):
    # a pool of worker processes; each worker runs one job at a time
    pool = ProcessPoolExecutor(max_workers=config["fixed"]["n_workers"], mp_context=get_context("spawn"))

    # submit all the jobs (which run in the background)
    futures = []
    for job_id in range(len(jobs)):
        future = pool.submit(run_job, job_id, jobs[job_id], config)
        futures.append(future)
    print("submitted " + str(len(futures)) + " jobs")

    # wait for each job to finish, and collect what it returned
    results = []
    for future in futures:
        results.append(future.result())

    pool.shutdown()
    return results


def get_test_loss(result):
    return result["test_loss"]


def collect(config, results, config_path):
    out_dir = config["fixed"]["out_root"]

    # keep a copy of the config with the results
    shutil.copy(config_path, os.path.join(out_dir, "sweep_config.json"))

    # summary of all jobs, best (lowest test loss) first
    results = sorted(results, key=get_test_loss)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    for result in results:
        print(result)

    # zip the whole output folder into sweep_results.zip
    zip_path = shutil.make_archive(out_dir, "zip", root_dir=out_dir)
    return zip_path