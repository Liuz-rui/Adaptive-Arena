# -*- coding: utf-8 -*-

import numpy as np
from dataset import *
from utils import *
from setting import *
from selection_strategy import *



def get_index(R_0,data,data_num,method,model_index):
    if method == 'Random':
        while True:
            i,j = np.random.choice(range(model_index),2,replace=False)
            if params.is_simu or data_num[i][j]>0:
                return i,j
            
    if method == 'Nearest':
        min_dis = np.inf
        for i in range(model_index):
            for j in range(model_index):
                if data_num[i][j]>0:
                    dis = np.abs(R_0[i]-R_0[j])
                    if dis<min_dis:
                        min_dis = dis
                        min_i = i
                        min_j = j
        return min_i,min_j
    
    if method == 'D-optim':
        while True:
            max_i,max_j = np.random.choice(range(model_index),2,replace=False)
            if params.is_simu or data_num[max_i][max_j]>0:
                break
        # Calculate Infomation Matrix for step t
        Info = np.zeros([model_index-1,model_index-1])
        for t in range(len(data['model_a'])):
            i, j = data['model_a'][t], data['model_b'][t]
            pred = get_pred(R_0,i,j)
            if i==model_index-1:
                Info[j][j] += pred*(1-pred)
            elif j==model_index-1:
                Info[i][i] += pred*(1-pred)
            else:
                Info[i][j] -=pred*(1-pred)
                Info[j][i] -=pred*(1-pred)
                Info[i][i] +=pred*(1-pred)
                Info[j][j] +=pred*(1-pred)
        max_Det = 0
        for i in range(model_index):
            for j in range(model_index):
                if data_num[i][j]>0:
                    Delta_Info = np.zeros([model_index-1,model_index-1])
                    pred = get_pred(R_0,i,j)
                    if i==model_index-1:
                        Delta_Info[j][j] += pred*(1-pred)
                    elif j==model_index-1:
                        Delta_Info[i][i] += pred*(1-pred)
                    else:
                        Delta_Info[i][j] -= pred*(1-pred)
                        Delta_Info[j][i] -= pred*(1-pred)
                        Delta_Info[i][i] += pred*(1-pred)
                        Delta_Info[j][j] += pred*(1-pred)
                    #Select Max D-Info
                    Det = np.linalg.det(Info+Delta_Info)
                    if Det > max_Det:
                        max_Det = Det
                        max_i = i
                        max_j = j
        return max_i,max_j
    
    if method == 'A-optim':
        while True:
            min_i,min_j = np.random.choice(range(model_index),2,replace=False)
            if params.is_simu or data_num[min_i][min_j]>0:
                break
        # Calculate Infomation Matrix for step t
        Info = np.zeros([model_index-1,model_index-1])
        for t in range(len(data['model_a'])):
            i, j= data['model_a'][t], data['model_b'][t]
            pred = get_pred(R_0,i,j)
            if i==model_index-1:
                Info[j][j] += pred*(1-pred)
            elif j==model_index-1:
                Info[i][i] += pred*(1-pred)
            else:
                Info[i][j] -= pred*(1-pred)
                Info[j][i] -= pred*(1-pred)
                Info[i][i] += pred*(1-pred)
                Info[j][j] += pred*(1-pred)
        min_trace = np.inf
        for i in range(model_index):
            for j in range(model_index):
                if data_num[i][j]>0:
                    Delta_Info = np.zeros([model_index-1,model_index-1])
                    pred = get_pred(R_0,i,j)
                    if i==model_index-1:
                        Delta_Info[j][j] += pred*(1-pred)
                    elif j==model_index-1:
                        Delta_Info[i][i] += pred*(1-pred)
                    else:
                        Delta_Info[i][j] -= pred*(1-pred)
                        Delta_Info[j][i] -= pred*(1-pred)
                        Delta_Info[i][i] += pred*(1-pred)
                        Delta_Info[j][j] += pred*(1-pred)
                    #Select Max A-Info
                    try:
                        trace = np.trace(np.linalg.inv(Info+Delta_Info))
                    except:
                        continue
                    if trace < min_trace:
                        min_trace = trace
                        min_i = i
                        min_j = j
        return min_i,min_j

    if method == 'Ada-Pair':
        Info = np.zeros([model_index*(model_index-1)//2])
        num_matrix = np.zeros(model_index*(model_index-1)//2)
        for t in range(len(data['model_a'])):
            i, j = data['model_a'][t], data['model_b'][t]
            pred = get_pred(R_0,i,j)
            x = min(i,j)
            y = max(i,j)
            z = x*model_index+y-(x+1)*(x+2)//2
            num_matrix[z] += 1
            Info[z] += pred*(1-pred)
      
        max_Pta = -np.inf
        for i in range(model_index):
            for j in range(model_index):
                if data_num[i][j]>0:
                    pred = get_pred(R_0,i,j)
                    x = min(i,j)
                    y = max(i,j)
                    z = x*model_index+y-(x+1)*(x+2)//2
                    Pta = np.sqrt(1/(Info[z]+1e-3)/(num_matrix[z]+1e-3))-np.sqrt(1/(Info[z]+pred*(1-pred)+1e-3)/(num_matrix[z]+1+1e-3))
                    if Pta > max_Pta:
                        max_Pta = Pta
                        max_i = i
                        max_j = j
        return max_i,max_j