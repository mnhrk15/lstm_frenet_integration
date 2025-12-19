# -*- coding: utf-8 -*-
"""
Created on Sun Mar  1 23:17:07 2020
@author: yansong
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import read_data

#定义参数
num_feature = 5
batch_size = 30
rnn_size = 400
output_size = 1
learning_rate = 0.0005

#可以一次性输入行人全程轨迹，同时输入时间
#在predict函数内部根据所处时间点截取出对应的轨迹片段，更方便预测和计算误差
#一次性将预测结果输出
#归一化前后cost计算标准不同
def predict(pdt):
    y = pdt[0]
    x = pdt[1]
    
    #数据归一化
    y_minmax = max(y)-min(y)
    x_minmax = max(x)-min(x)
    y_min = min(y)
    x_min = min(x)
    trajectory_n = np.vstack(((y-y_min)/y_minmax,(x-x_min)/x_minmax))
    
    testing_X = []
    testing_Y = []

    for i in range(len(trajectory_n[0])-num_feature):
        testing_X.append(trajectory_n[:,i:i+num_feature])
        testing_Y.append(trajectory_n[:,i+num_feature])
    
    with tf.Session() as sess:
        #载入模型结构
        saver = tf.train.import_meta_graph('models/my_model.ckpt.meta')
        #载入模型参数
        saver.restore(sess,'models/my_model.ckpt')
        #根据tensor名字获取到对应tensor
        cost = sess.graph.get_tensor_by_name('cost:0')
        prediction = sess.graph.get_tensor_by_name('prediction:0') #batch_size*2
        #根据名字获取operation
        train_step = sess.graph.get_operation_by_name('optimizer')
        
        #把测试集载入进行计算
        print(sess.run(cost,feed_dict={'inputs:0':testing_X,'targets:0':testing_Y})/len(testing_X))
        prediction = sess.run(prediction,feed_dict={'inputs:0':testing_X,'targets:0':testing_Y})
        
        prediction = np.transpose(prediction)
        prediction[1] = prediction[1,:]*x_minmax+x_min
        prediction[0] = prediction[0,:]*y_minmax+y_min
        
        
        plt.figure()
        plt.cla()
        plt.axis('equal')
        plt.ylim(min(y), max(y))
        plt.xlim(min(x), max(x))
        plt.plot(pdt[1,:],pdt[0,:], '-og')
        plt.plot(prediction[1,:],prediction[0,:], '-or')
        
        
        return prediction

def main():
    ob=read_data.preprocess('intersection02.csv')
    
    #生成预测轨迹
    preds = []
    for pdt in ob:
        preds.append(predict(pdt))
    
    plt.figure()
    plt.cla()
    plt.axis('equal')
    plt.ylim(5, 15)
    plt.xlim(0, 25)
    for i in range(len(ob)):
        pdt = ob[i]
        prediction = preds[i]
        plt.plot(pdt[1,:],pdt[0,:], '-og')
        plt.plot(prediction[1,:],prediction[0,:], '-or')
    
    return preds