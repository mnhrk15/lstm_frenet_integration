# -*- coding: utf-8 -*-
"""
Created on Sun Sep 29 16:19:07 2019

@author: nakanolabpc30
"""

import numpy as np

'''
数据预处理，根据行人ID将坐标点数据分组存入列表all_ped_data中
视频帧率为30，因此每6帧取一次数据
'''
def preprocess(file_path):
    all_ped_data = []
    data = np.genfromtxt(file_path,delimiter=',',encoding='utf-8')
    #data = np.genfromtxt(file_path,delimiter=',')
    numPeds = np.size(np.unique(data[1,:]))
    
    for ped in range(numPeds):
        traj = data[:,data[1,:]==ped]
        traj = traj[[2,3],:]
        all_ped_data.append(traj)
    return all_ped_data