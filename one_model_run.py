import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json

import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch import optim
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path

from autoencoder_mod import FizeauDataset
from configurable_model import ConfigureModel, configAutoenc, random_indices, give_configuration, setup_logging
from astropy.io import fits

from astropy.visualization import ZScaleInterval, ImageNormalize, AsinhStretch

import logging
import os
from datetime import datetime
import argparse

log_file = setup_logging()
logging.info('--------------------------------')
logging.info('Starting single model training run')
logging.info(f'Log file: {os.path.abspath(log_file)}')

parser = argparse.ArgumentParser()
parser.add_argument("--training_epochs", type=int, default=100)
parser.add_argument("--encoder_layers", type=int, default=4)
parser.add_argument("--learning_rate", type=float, default=0.001)
parser.add_argument("--batch_part", type=float, default=0.25)
args = parser.parse_args()

training_frac = 0.8
N = 1001
n_training = int(N*training_frac)
training_epochs = args.training_epochs

device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data = Path(r"simulated_images_varied_tip_and_tilt_1000")
data = sorted(data.glob("*.fits"))
print(len(data))

dataset = FizeauDataset(data, log=True)

idxs = np.arange(0, N)
np.random.shuffle(idxs)

train_idxs = idxs[:n_training]
validation_idxs = idxs[n_training : n_training + (N-n_training)//2]
test_idxs = idxs[n_training+(N-n_training)//2 :]


train_dataset = Subset(dataset, train_idxs)
validation_dataset = Subset(dataset, validation_idxs)
test_dataset = Subset(dataset, test_idxs)

validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

loss = nn.L1Loss()
#out_root = Path("/home/ipa/quanz/user_accounts/efolch/semproj/code/model_benchmark")
out_root = Path(r"C:\Users\Elena\OneDrive - ETH Zurich\Dokumente\HS26\MSc semester project")


enc = args.encoder_layers
lr = args.learning_rate
batch_part = args.batch_part

configuration = {
"model": {"n_encoder_layers": enc},
"training": {"learning_rate": lr, "batch_part": batch_part}
}

json_str = json.dumps(configuration, indent=4)
with open("model_configuration.json", "w") as f:
    f.write(json_str)

with open("model_configuration.json", "r") as file:
    model_configuration = json.load(file)

configuration = model_configuration["model"]

batch_size = int(n_training*batch_part)
train_loader = DataLoader(train_dataset, batch_size, shuffle=True)

model = configAutoenc(in_channels=1, in_height=60, configuration=ConfigureModel(**configuration))
optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

loss_per_epoch = np.zeros(training_epochs)
validation_loss_per_epoch = []
epochs_w_no_improvement = 0
best_model = model

val_dir = out_root / "single_model_run" / "validation_progress"
if not val_dir.is_dir():
            val_dir.mkdir(parents=True)

logging.info('starting training loop')
for epoch in range(training_epochs):
    logging.info(f"Epoch [{epoch + 1}/{training_epochs}]")
    model.train()
    batch_losses = []
    
    for batch_index, (data, _, _, _) in enumerate(tqdm(iter(train_loader))):
        # Move data and targets to the device (GPU/CPU)
        data = data.to(device)

        # Forward pass: compute the model output
        reconstructed, bottleneck_rep, _, _ = model(data)
        batch_loss = loss(reconstructed, data)
        batch_losses.append(batch_loss.detach().numpy())

        # Backward pass: compute the gradients
        optimizer.zero_grad()
        batch_loss.backward()

        # Optimization step: update the model parameters
        optimizer.step()

    #compute mean loss of current epoch
    loss_per_epoch[epoch] = np.mean(batch_losses)

    validation_loss = []
    model.eval()
    with torch.no_grad():
            
        for val_data in validation_loader:
            val_img, opd, tip, tilt = val_data
            val_reconstructed, _, _, _ = model(val_img)
            validation_loss.append(loss(val_reconstructed, val_img))

    validation_loss_per_epoch.append(np.mean(validation_loss))

    hdr = fits.Header()
    hdr["OPD"] = float(opd.detach().numpy()[0])
    hdr["TIP"] = float(tip.detach().numpy()[0])
    hdr["TILT"] = float(tilt.detach().numpy()[0])
    hdr["epoch"] = int(epoch)
    fits.writeto(filename=val_dir / f"validation_image_after_epoch_{epoch}.fits",data= val_reconstructed.detach().numpy()[0][0],header=hdr, overwrite=True)
        
    if epoch >=1:
        if validation_loss_per_epoch[epoch] > validation_loss_per_epoch[epoch-1]:
            epochs_w_no_improvement += 1
        else: epochs_w_no_improvement = 0
        
        if epochs_w_no_improvement > 5:
            break
        else:
            best_model = model
logging.info('finished training loop')



subset = test_loader.dataset
model.eval()

conf_dir = out_root / "single_model_run" / "reconstructions" / f"encoder_layers={enc}_learning_rate={lr}_batch_part={batch_part}_training_epochs={training_epochs}"
if not conf_dir.is_dir():
    conf_dir.mkdir(parents=True)

loss_dir = out_root / "single_model_run" / "loss_curves" 
if not loss_dir.is_dir():
        loss_dir.mkdir(parents=True)
np.save(loss_dir/f"loss_per_epoch", loss_per_epoch)

latent_dir = out_root / "single_model_run" / "latent_representations" 
if not latent_dir.is_dir():
        latent_dir.mkdir(parents=True)

with torch.no_grad():
    for i, test_data in enumerate(subset):
        test_img, opd, tip, tilt = test_data
        test_img = torch.unsqueeze(test_img, dim=0) #image needs to have shape (1, 1, H, W)
        reconstructed, bn_rep, latent_reps, _ = model(test_img)

        src = Path(subset.dataset.files[subset.indices[i]])
        hdr = fits.Header()
        hdr["OPD"] = float(opd)
        hdr["TIP"] = float(tip)
        hdr["TILT"] = float(tilt)
        hdr["SOURCE"] = src.name

        fits.writeto(conf_dir / f"{src.stem}_original.fits", test_img.detach().numpy()[0], hdr, overwrite=True)
        fits.writeto(conf_dir / f"{src.stem}_reconstructed.fits", reconstructed.detach().numpy()[0], hdr, overwrite=True)

        for m in range(enc):
             
             fits.writeto(latent_dir / f"img_{i}_latent_image_encoder_layer_{m}.fits", latent_reps[m].detach().numpy()[0, 30], hdr, overwrite=True)
             fits.writeto(latent_dir / f"img_{i}_latent_image_decoder_layer_{m}..fits", latent_reps[m+enc].detach().numpy()[0, 30], hdr, overwrite=True)
        fits.writeto(latent_dir / f"img_{i}bottleneck_image.fits", bn_rep.detach().numpy()[0, 100], hdr, overwrite=True)
        
logging.info(f"wrote {len(subset)} frame pairs to {conf_dir}")