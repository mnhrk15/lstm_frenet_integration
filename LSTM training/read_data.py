# -*- coding: utf-8 -*-
"""
Created on Sun Sep 29 16:19:07 2019

@author: nakanolabpc30
"""

import numpy as np
import matplotlib.pyplot as plt

'''
数据预处理，根据行人ID将坐标点数据分组存入列表all_ped_data中
'''
def preprocess(file_path):
    all_ped_data = {}
    data = np.genfromtxt(file_path,delimiter=',')
    numPeds = np.size(np.unique(data[1,:]))
    
    for ped in range(1,numPeds+1):
        traj = data[:,data[1,:]==ped]
        traj = traj[[3,2],:]
        all_ped_data[ped] = traj
    return all_ped_data

'''
根据设定的输入坐标点数num_feature将数据切分成num_feature+1大小的片段
其中0~num_feature项存入列表same_size_data_X，第num_feature+1项存入列表same_size_data_Y
取same_size_data_X/same_size_data_Y中的60%，20%，20%作为训练集，验证集和测试集
X格式为五个点的坐标 array([[1,1,1,1,1],
                          [1,1,1,1,1]])
Y格式为一个点的坐标 array([1,1])
'''
def aline_data(file_path,num_feature):
    all_ped_data = preprocess(file_path)
    for pedID,_ in all_ped_data.copy().items():
        if all_ped_data[pedID].shape[1]<=num_feature:
            del all_ped_data[pedID]
    
    same_size_data_X = []
    same_size_data_Y = []
    for pedID in all_ped_data:
        hm_group = all_ped_data[pedID].shape[1]//(num_feature+1)
        
        for i in range(hm_group):
            same_size_data_X.append(all_ped_data[pedID][:,i*(num_feature+1):(i+1)*(num_feature+1)-1])
            same_size_data_Y.append(all_ped_data[pedID][:,(i+1)*(num_feature+1)-1])
        
    training_X = []
    training_Y = []
    dev_X = []
    dev_Y = []
    testing_X = []
    testing_Y = []
    
    for j in range(len(same_size_data_X)):
        if j<len(same_size_data_X)*0.6:
            training_X.append(same_size_data_X[j])
            training_Y.append(same_size_data_Y[j])
        elif (j>=len(same_size_data_X)*0.6 and j<len(same_size_data_X)*0.8):
            dev_X.append(same_size_data_X[j])
            dev_Y.append(same_size_data_Y[j])
        else:
            testing_X.append(same_size_data_X[j])
            testing_Y.append(same_size_data_Y[j])
    return training_X, training_Y, dev_X, dev_Y, testing_X, testing_Y

'''
按照给定的batch size依次返回数据
'''
def next_batch(batch, batch_size, filt_X, filt_Y):
    x_batch = []
    y_batch = []
    for i in range(batch_size):
        x_batch.append(filt_X[batch*batch_size+i])
        y_batch.append(filt_Y[batch*batch_size+i])
    return x_batch, y_batch

'''
输出训练集training，验证集dev，测试集testing的长度
并选取部分样本画图
'''
if __name__== '__main__':
    num_feature = 5
    training_X, training_Y, dev_X, dev_Y, testing_X, testing_Y = aline_data('world_coordinate_inter_adjustedFrameID.csv',num_feature)
    print(len(training_X))
    print(len(dev_X))
    print(len(testing_X))
    
    plt.figure()
    plt.cla()
    for i in range(12):
        plt.plot(np.append(testing_X[i][0,:],testing_Y[i][0]),np.append(testing_X[i][1,:],testing_Y[i][1]), '-og')#实际轨迹，将x和y_拼接
        plt.plot(testing_Y[i][0],testing_Y[i][1], 'or')#实际值y_