

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvAutoencoderRGBD(nn.Module):
    def __init__(self):
        super(ConvAutoencoderRGBD, self).__init__()
        # --- Encoder ---
        self.enc1 = nn.Sequential(
            nn.Conv2d(6, 32, 3, stride=2, padding=1),   # [B, 32, H/2, W/2]
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # [B, 64, H/4, W/4]
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 256, 3, stride=2, padding=1), # [B, 256, H/8, W/8]
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # --- Decoder (miroir de l’encoder) ---
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(32, 6, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()  # sortie entre [0,1] adaptée aux images
        )

    def forward(self, x):
        # Encoder
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)

        # Decoder
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)

        return x

class ConvAutoencoderRGB(nn.Module):
    def __init__(self):
        super(ConvAutoencoderRGB, self).__init__()
        # --- Encoder ---
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),   # [B, 32, H/2, W/2]
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # [B, 64, H/4, W/4]
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 256, 3, stride=2, padding=1), # [B, 256, H/8, W/8]
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # --- Decoder (miroir de l’encoder) ---
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()  # sortie entre [0,1] adaptée aux images
        )

    def forward(self, x):
        # Encoder
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)

        # Decoder
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)

        return x


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        # --- Encoder ---
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),   # [B, 32, H/2, W/2]
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # [B, 64, H/4, W/4]
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 256, 3, stride=2, padding=1), # [B, 256, H/8, W/8]
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # --- Decoder (miroir de l’encoder) ---
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()  # sortie entre [0,1] adaptée aux images
        )

    def forward(self, x):
        # Encoder
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)

        # Decoder
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)

        return x
