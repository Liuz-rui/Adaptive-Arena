# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from utils import *
from model import *
from setting import *
class Dataset(object):

    def __init__(self, data_path,is_simu,model_num,method):
        
        self.data_path = data_path
        self.is_simu = is_simu
        self.model2index = {}
        self.index2model = []
        self.device = torch.device("cuda") if params.device=='cuda' else torch.device("cpu")
        if is_simu:
            self.model_num = model_num
            self.data_num = np.tril(np.ones([self.model_num,self.model_num]),k=-1)
        else:
            df = pd.read_csv(data_path)
            self.model_num = model_num
            params.model_num = self.model_num
            self.data = self.df2dict(df)
            self.judge2data = self.prepare_data() 
            self.data_num_init = self.get_data_num()
            self.data_num  = self.get_data_num()
        #self.R_star = self.get_true()
    
    #prepare data
    def df2dict(self,df):
        data = {'model_a':[],'model_b':[],'label':[]}
        m = 0
        for index,item in df.iterrows():
            if item['model_a'] not in self.model2index.keys():
                self.model2index[item['model_a']] = m
                self.index2model.append(item['model_a'])
                m += 1
            if item['model_b'] not in self.model2index.keys():
                self.model2index[item['model_b']] = m
                self.index2model.append(item['model_b'])
                m += 1
            data['model_a'].append(self.model2index[item['model_a']])
            data['model_b'].append(self.model2index[item['model_b']])
            winner = item['winner']
            if winner == "model_a":
                sa = 1
            elif winner == "model_b":
                sa = 0
            else:
                sa = 0.5
            data['label'].append(sa)
        return data
    
    #data2dict
    def prepare_data(self):
        data = self.data
        judge2data = [[[] for j in range(self.model_num)] for i in range(self.model_num)]
        for i in range(len(data['model_a'])):
            if data['model_a'][i]<data['model_b'][i]:
                judge2data[data['model_a'][i]][data['model_b'][i]].append(data['label'][i])
            else:
                judge2data[data['model_b'][i]][data['model_a'][i]].append(1-data['label'][i])
        return judge2data
    
    #Count the number of times each model pair can still be sampled
    def get_data_num(self):
        data_num = np.zeros((self.model_num,self.model_num))
        for i in range(self.model_num):
            for j in range(self.model_num):
                data_num[i][j] = len(self.judge2data[i][j])
        return data_num
    
    # get ground-truth
    def get_true(self):
        R_star = np.load(self.data_path.split('.')[0]+'.npy')
        return R_star
    
    def get_ground_truth(self):
        net = m_ELO(self.model_num).to(self.device)
        R_star = net.get_R(self.data,2000)
        np.save(self.data_path.split('.')[0]+'.npy',R_star)
        
    # get_sample for model pair (i,j)
    def get_sample(self,i,j):
        if self.is_simu:
            pred = get_pred(self.R_star,i,j)
            return np.random.choice([0,0.5,1],p=((1-pred)**2,2*pred*(1-pred),pred**2))
        else:
            times = int(self.data_num_init[i][j]-self.data_num[i][j])
            self.data_num[i][j] -= 1
            label = self.judge2data[i][j][times]
            return label