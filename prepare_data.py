# -*- coding: utf-8 -*-
"""
Created on Thu Sep 25 10:37:08 2025

@author: ustc
"""

import pandas as pd
import numpy as np
import torch
from dataset import *
from utils import *
from setting import *
from selection_strategy import *

def get_ground_truth():
    seed = 2023
    device = torch.device("cuda") if params.device=='cuda' else torch.device("cpu")
    params.C = np.log(10)/400
    dataset = Dataset(params.data_path,params.is_simu,params.model_num,params.method) 
    dataset.get_ground_truth()

if __name__=='__main__':
    get_ground_truth()