import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image #pillow library used for handling images
from torchvision import transforms
import numpy as np

from astropy.io import fits

class ConvBlock(nn.Module):
   def __init__(self, in_channels, out_channels): #input shape (in_channels, 60, 60)
      super().__init__()
      self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=2) #output shape (out_channels, 30, 30)
      self.gn = nn.GroupNorm(8, out_channels)
   def forward(self, x):
    x = self.conv(x)
    x = self.gn(x)
    x = F.relu(x)

    return x

class ConvTBlock(nn.Module):
   def __init__(self, in_channels, out_channels):
      super().__init__()
      self.convT = nn.ConvTranspose2d(in_channels, out_channels, 3, stride=2, padding=1, output_padding=1)
      self.gn = nn.GroupNorm(8, out_channels)
   def forward(self, x):
      x = self.convT(x)
      x = self.gn(x)
      x = F.relu(x)

      return x

class InterpConv(nn.Module):
   def __init__(self, in_channels, out_channels): #input shape (in_channels, 60, 60)
      super().__init__()
      self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1) #output shape (out_channels, 30, 30)
      self.gn = nn.GroupNorm(8, out_channels)
   def forward(self, x):
      new_size = (int(1.8*x.shape[-2]), int(1.8*x.shape[-1]))
      x = nn.functional.interpolate(x, size=new_size, mode='bilinear')
      x = self.conv(x)
      #x = self.gn(x)
      x = F.relu(x)

      return x

class outputInterpConv(nn.Module):
   def __init__(self, in_channels, out_channels, out_shape): #input shape (in_channels, 60, 60)
      super().__init__()
      self.out_shape = out_shape
      self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1) #output shape (out_channels, 30, 30)
   def forward(self, x):
      x = nn.functional.interpolate(x, size=self.out_shape, mode='bilinear')
      x = self.conv(x)

      return x


class autoenc(nn.Module):
    def __init__(self, in_channels, encoder_channels=(32, 64, 128, 256), decoder_channels=(256, 128, 64, 32), bottleneck_channels=512):  #(1, 60, 60)
        '''
        INPUTS:
        - in_channels (int): Number of channels in the input image
        - encoder_channels (sequence of 4 ints): Output channels of the 4 encoder blocks;
            the decoder mirrors these in reverse order
        - bottleneck_channels (int): Channels in the latent (bottleneck) layer

        The depth (4 encoder blocks, bottleneck, 4 decoder blocks, output layer) is fixed,
        because the output layer's padding is chosen to give back a 60x60 image.
        '''
        super().__init__()
        if (len(encoder_channels) != 4) or (len(decoder_channels) != 4):
            raise ValueError(f'encoder_channels and decoder_channels must have 4 entries, got {len(encoder_channels)} and {len(decoder_channels)}')
        c1, c2, c3, c4 = encoder_channels
        d1, d2, d3, d4 = decoder_channels

        #encoder
        self.conv1 = ConvBlock(in_channels, c1) #(32, 30, 30)
        self.conv2 = ConvBlock(c1, c2) #(64, 15, 15)
        self.conv3 = ConvBlock(c2, c3) #(128, 8, 8)
        self.conv4 = ConvBlock(c3, c4) #(256, 4, 4)

        #bottleneck
        self.bottleneck = nn.Sequential(nn.Conv2d(c4, bottleneck_channels, kernel_size=3, padding=1, stride=2), 
                                                  nn.GroupNorm(8, bottleneck_channels), 
                                                  nn.ReLU())#ConvBlock(c4, bottleneck_channels) #(512, 2, 2)

        #decoder
        self.convT1 = ConvTBlock(bottleneck_channels, d1) #(256, 4, 4)
        self.convT2 = ConvTBlock(d1, d2) #(128, 8, 8)
        self.convT3 = ConvTBlock(d2, d3) #(64, 16, 16)
        self.convT4 = ConvTBlock(d3, d4) #(32, 32, 32)

        self.output = nn.ConvTranspose2d(d4, 1, kernel_size=3, stride=2, padding=3, output_padding=1) #(1, 60, 60)
        #self.output = outputInterpConv(d4, 1, (60, 60))

    def forward(self, x):
       x1 = self.conv1(x)
       x2 = self.conv2(x1)
       x3 = self.conv3(x2)
       x4 = self.conv4(x3)

       latent = self.bottleneck(x4)

       q4 = self.convT1(latent)
       q3 = self.convT2(q4)
       q2 = self.convT3(q3)
       q1 = self.convT4(q2)

       output = F.sigmoid(self.output(q1))

       layers = [x1, x2, x3, x4, q4, q3, q2, q1]

       return latent, output, layers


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

      opd = torch.tensor(float(hdr["OPD"]), dtype=torch.float32)

      img = np.astype(img, np.float32)
      img = torch.from_numpy(img)
      img = torch.unsqueeze(img, dim=0)
      img = self.rescale(img, 0, 1)

      return img , opd




