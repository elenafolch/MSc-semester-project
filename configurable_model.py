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


class ConfigureModel:
    def __init__(self, n_encoder_layers):
        self.n_encoder_layers = n_encoder_layers


class configAutoenc(nn.Module):
    def __init__(self, in_channels, in_height, configuration: ConfigureModel):  #(1, 60, 60)
            super().__init__()
            self.in_channels = in_channels
            self.in_height = in_height
            self.n_encoder_layers = configuration.n_encoder_layers

            height = in_height
            input_maps = in_channels
            feature_maps = 32
            kernel_size = 4
            padding = 3
            stride = 2
            dilation = 1 #default value

            for i in range(self.n_encoder_layers):
                  encoder_layer = nn.Sequential(nn.Conv2d(input_maps, feature_maps, kernel_size=kernel_size, padding=padding, stride=stride), 
                                                  nn.GroupNorm(num_groups=8, num_channels=feature_maps), 
                                                  nn.ReLU())
                  setattr(self, f"e{i}", encoder_layer)
                  
                  input_maps = feature_maps
                  feature_maps = 2*feature_maps
                  height = int((height + 2*padding - dilation * (kernel_size - 1) - 1)/stride + 1)

            self.bottleneck = nn.Sequential(nn.Conv2d(input_maps, feature_maps, kernel_size=kernel_size, padding=padding, stride=stride), 
                                                  nn.GroupNorm(8, feature_maps), 
                                                  nn.ReLU())
            
            decoded_feature_maps = input_maps
            height = int((height + 2*padding - dilation * (kernel_size - 1) - 1)/stride + 1)
            self.bottleneck_dim = height

            kernel_size = 4
            stride=2
            padding=3
            output_padding=1
            

            for i in range(self.n_encoder_layers):
                  decoder_layer = nn.Sequential(nn.ConvTranspose2d(in_channels=feature_maps, out_channels=decoded_feature_maps, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding), 
                                     nn.GroupNorm(8, decoded_feature_maps), 
                                     nn.ReLU())
                  setattr(self, f"d{i}", decoder_layer)
                  
                  feature_maps = decoded_feature_maps
                  decoded_feature_maps = decoded_feature_maps//2

            self.output = nn.Sequential(nn.ConvTranspose2d(feature_maps, self.in_channels, kernel_size=2, stride=2, padding=5, dilation=1, output_padding=0)
                                        )


    def forward(self, x):
            latent_reps = []
            for i in range(self.n_encoder_layers):
                  new_x = getattr(self, f"e{i}")(x)
                  latent_reps.append(new_x)
                  x = new_x

            bottleneck_rep = self.bottleneck(x)
            x = bottleneck_rep

            for i in range(self.n_encoder_layers):
                              new_x = getattr(self, f"d{i}")(x)
                              latent_reps.append(new_x)
                              x = new_x

            output = self.output(x)
            output = (output - output.min()) / (output.max() - output.min() + 1e-9)
            
            return output, bottleneck_rep, latent_reps, self.bottleneck_dim
            
def random_indices(low, high, size, tuples):
       """
       returns an array containing random tuples of indices without repetition
       """

       if tuples > (high - low)**size:
        raise ValueError(f"{tuples} exceeds number of existing distinct tuples")
       
       index_tuples = []
       combinations = set()

       while len(index_tuples) < tuples:
              indices = tuple(np.random.randint(low=low, high=high, size=size))
              if indices not in combinations:
                     index_tuples.append(indices)
                     combinations.add(indices)
              
       return np.array([index_tuples]).reshape((tuples, size))


def give_configuration(indices, parameter_grid):
    indices = indices.astype(int)
    lr = parameter_grid["learning_rate"][indices[0]]
    batch = parameter_grid["batch_part"][indices[1]]
    enco = parameter_grid["n_encoder_layers"][indices[2]]
    return [f"learning rate {lr}, batch part {batch}, encoder layers {enco}"], lr, batch, enco




def setup_logging(log_dir='logs', prefix='train'):
    '''
    Log to the console and to a timestamped ``<prefix>_<YYYYmmdd_HHMMSS>.log`` file.

    INPUTS:
    - log_dir (str): Directory for the log file (created if needed)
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