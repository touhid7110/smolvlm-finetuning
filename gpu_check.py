import os # to deal with files
import numpy as np
#import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import random_split
from torch.utils.data import Subset

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)