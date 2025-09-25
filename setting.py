# -*- coding: utf-8 -*-
import argparse

parser = argparse.ArgumentParser(description='KCAT')

parser.add_argument('--device', type=str, default='cuda', help='cuda, cpu')
parser.add_argument('--seed', type=list, default=[2023,2024,2025,2026,2027], help='the random seed,2023,2024,2025,2026,2027')
parser.add_argument('--model_num', type=int, default=20, help='the num of models')
parser.add_argument('--data_path', type=str, default='data/Chatbot.csv', help='data path')
parser.add_argument('--is_simu', type=bool, default=True, help='True or False')
parser.add_argument('--learning_rate', type=float, default=1e-1, help='learning rate')
parser.add_argument('--method', type=str, default='m-ELO', help="estimation method: m-ELO,ELO")
parser.add_argument('--select_method', type=str, default='D-optim', help="selection method:random,Nearest,Ada-Pair,A-optim,D-optim")
params = parser.parse_args()