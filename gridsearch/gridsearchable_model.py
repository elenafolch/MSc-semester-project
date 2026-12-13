import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image #pillow library used for handling images
from torchvision import transforms
import numpy as np

from astropy.io import fits
import json

import logging
import os
from datetime import datetime



class modelo(nn.Module):
    def __init__(self, in_channels, in_height, encoder_layers, layer_channels):  #(1, 60, 60)
            super().__init__()
            if encoder_layers > 5 or encoder_layers < 1 or type(encoder_layers)!=int:
                    raise ValueError(f'encoder_layers must be an integer in [1, 5]')
            if len(layer_channels) != encoder_layers:
                    raise ValueError(f'layer_channels needs to have {encoder_layers} values, got {len(layer_channels)}')

            self.encoder_layers = encoder_layers

            height = in_height
            input_maps = in_channels
            kernel_size = 3
            padding = 1
            stride = 2
            dilation = 1 #default value

            for i in range(encoder_layers):
                  encoder_layer = nn.Sequential(nn.Conv2d(input_maps, layer_channels[i], kernel_size=kernel_size, stride=stride, padding=padding), 
                                                  nn.ReLU())
                  setattr(self, f"e{i}", encoder_layer)
                  
                  input_maps = layer_channels[i]
                  height = int((height + 2*padding - dilation * (kernel_size - 1) - 1)/stride + 1)

            bottleneck_channels = 2*layer_channels[-1]
            self.bottleneck = nn.Sequential(nn.Conv2d(input_maps, bottleneck_channels, kernel_size=kernel_size, padding=padding, stride=stride), 
                                                  nn.ReLU())
            
            height = int((height + 2*padding - dilation * (kernel_size - 1) - 1)/stride + 1)

            kernel_size = 3
            stride=2
            padding=1
            output_padding=1
            
            input_maps = bottleneck_channels

            for i in range(encoder_layers):
                  decoder_layer = nn.Sequential(nn.ConvTranspose2d(in_channels=input_maps, out_channels=layer_channels[-i-1], kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding), 
                                     nn.ReLU())
                  setattr(self, f"d{i}", decoder_layer)
                  input_maps = layer_channels[-i-1]


            self.output = nn.Sequential(nn.ConvTranspose2d(input_maps, in_channels, kernel_size=3, stride=2, padding=3, output_padding=1))


            
    def forward(self, x):
            latent_reps = []
            for i in range(self.encoder_layers):
                  new_x = getattr(self, f"e{i}")(x)
                  latent_reps.append(new_x)
                  x = new_x

            bottleneck_rep = self.bottleneck(x)
            x = bottleneck_rep
            
            for i in range(self.encoder_layers):
                              new_x = getattr(self, f"d{i}")(x)
                              latent_reps.append(new_x)
                              x = new_x

            output = self.output(x)
            output = (output - output.min()) / (output.max() - output.min() + 1e-9)
            
            return output, bottleneck_rep, latent_reps



class FizeauDataset(Dataset):
   def __init__(self, files, log=False): #files are .fits
      super().__init__()
      self.files = files
      self.log = log

   def __len__(self):
      return len(self.files)

   def rescale(self, tens, lower, upper):
      # log stretch first: these PSFs span many orders of magnitude, and
      # log10 of a value already scaled into [0, 1] is -inf at the minimum
      if self.log:
         tens = torch.log10(tens.clamp(min=0) + 1e-9)

      mx = tens.max()
      mn = tens.min()

      return (tens - mn) / (mx - mn + 1e-9) * (upper - lower) + lower

   def __getitem__(self, index):
         img, hdr = fits.getdata(self.files[index], header=True)
   
         img = np.astype(img, np.float32)
         img = torch.from_numpy(img)
         img = torch.unsqueeze(img, dim=0)
         img = self.rescale(img, 0, 1)
   
         if "OPD" in hdr:
             opd = torch.tensor(float(hdr["OPD"]), dtype=torch.float32)
         else: opd = 0
         if ("TIP" in hdr) & ("TILT" in hdr):
             tip = torch.tensor(float(hdr["TIP"]), dtype=torch.float32)
             tilt = torch.tensor(float(hdr["TILT"]), dtype=torch.float32)
         else: tip, tilt = 0, 0
         
         return img, opd, tip, tilt