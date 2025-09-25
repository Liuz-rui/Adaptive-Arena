# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
from utils import *
from setting import *

class m_ELO(nn.Module):
    def __init__(self,num_model):
        super(m_ELO, self).__init__() 
        self.R = nn.Embedding(num_model,1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-1)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.device = torch.device("cuda") if params.device=='cuda' else torch.device("cpu")
        #self.sigmoid = nn.Sigmoid()
 
    def forward(self, x):
        i,j = x[:,0],x[:,1]
        R_i = self.R(i)
        R_j = self.R(j)
        p = torch.log(torch.tensor(10))/400*(R_i-R_j)
        return p
    
    def get_R(self,train_data,epoch):
        train_data = pd.DataFrame(train_data)
        x_train = train_data[['model_a','model_b']]
        y_train = train_data['label']
        train_set=TensorDataset(torch.from_numpy(x_train.values),torch.from_numpy(y_train.values).to(torch.float))
        train_loader = DataLoader(train_set,batch_size=len(x_train), shuffle=True)
        train_loss = np.inf
        
        for num in range(epoch):
            for data in train_loader:
                self.optimizer.zero_grad()#每次记得将梯度清零，否则梯度会累计。
                x, targets = data

                x = x.to(self.device)
                targets = targets.to(self.device)
                y_pred = self(x)
                loss = self.loss_fn(y_pred.reshape(-1), targets)
                loss.backward()
                self.optimizer.step()
                if (num % 50 == 0):
                    if np.abs(train_loss-loss.item())<1e-7:
                        break
                    if train_loss>loss.item():
                        train_loss = loss.item()
        return self.R.weight.flatten().detach().cpu().numpy()
    
class traditional_ELO(nn.Module):
    def __init__(self,num_model):
        super(traditional_ELO, self).__init__() 
        self.K = 4
        self.device = torch.device("cuda") if params.device=='cuda' else torch.device("cpu")
        self.R = torch.zeros(num_model).to(self.device)
        #self.sigmoid = nn.Sigmoid()
 
    def forward(self, x):
        i,j = x[:,0],x[:,1]
        R_i = self.R(i)
        R_j = self.R(j)
        p = torch.log(torch.tensor(10))/400*(R_i-R_j)
        return p
    
    def get_R(self,train_data,epoch):
        i = train_data['model_a'][-1]
        j = train_data['model_b'][-1]
        label = train_data['label'][-1]
        R_i = self.R[i]
        R_j = self.R[j]
        p = torch.sigmoid(torch.log(torch.tensor(10))/400*(R_i-R_j))
        self.R[i] += self.K*(label-p)
        self.R[j] -= self.K*(label-p)
        return self.R.detach().cpu().numpy()