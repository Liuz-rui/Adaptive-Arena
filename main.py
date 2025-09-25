# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import torch
from dataset import *
from utils import *
from setting import *
from selection_strategy import *

def adaptive_arena():
    for seed in params.seed:
        device = torch.device("cuda") if params.device=='cuda' else torch.device("cpu")
        params.C = np.log(10)/400
        dataset = Dataset(params.data_path,params.is_simu,params.model_num,params.method) 
        dataset.R_star = dataset.get_true()
        T = [1,2,5,10]
        aucs = []
    
        R_0 = 1000+np.zeros(dataset.model_num)
        data = {'model_a':[],'model_b':[],'label':[]}
        seed_torch(seed)
        if params.method == 'm-ELO':
            net = m_ELO(dataset.model_num)
            
        elif params.method == 'ELO':
            net = traditional_ELO(dataset.model_num)
        net = net.to(device)
        random_epoch = 100
        select_epoch = 1000
        test_epoch = 100
        for t in range(random_epoch):
            i,j = get_index(R_0,data,dataset.data_num,'Random',dataset.model_num)
            label = dataset.get_sample(i,j)
            data['model_a'].append(i)   
            data['model_b'].append(j)
            data['label'].append(label)
            if params.method == 'ELO':
                R_0 = net.get_R(data,1)
        if params.method != 'ELO':
            R_0 = net.get_R(data,1000)
        for t in range(select_epoch):
            i,j = get_index(R_0,data,dataset.data_num,params.select_method,dataset.model_num)
            label = dataset.get_sample(i,j)
            data['model_a'].append(i)
            data['model_b'].append(j)
            data['label'].append(label)
            R_0 = net.get_R(data,50)
            if (t+1)%test_epoch == 0 and (t+1)//test_epoch in T:
                aucs.append(AUC(dataset.R_star,R_0))
                print(seed,params.select_method,t,AUC(dataset.R_star,R_0))
        print(seed,params.select_method,aucs)

if __name__=='__main__':
    adaptive_arena()