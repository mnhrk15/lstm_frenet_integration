# -*- coding: utf-8 -*-
"""
Created on Sun Mar  1 23:17:07 2020
@author: yansong
"""

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import matplotlib.pyplot as plt
import read_data

#定义参数
num_feature = 5
batch_size = 30
rnn_size = 400
output_size = 1
learning_rate = 0.0005

# 生成数据
trajectory_y = np.arange(0,15,1)
trajectory_x = np.arange(-1.5,1.5,0.2)
trajectory = np.vstack((trajectory_y,trajectory_x))
noise = np.random.normal(0,0.05,trajectory.shape)
trajectory_r = trajectory+noise

#归一化
y_minmax = max(trajectory_r[0])-min(trajectory_r[0])
x_minmax = max(trajectory_r[1])-min(trajectory_r[1])
y_min = min(trajectory_r[0])
x_min = min(trajectory_r[1])
trajectory_n = np.vstack(((trajectory_r[0]-y_min)/y_minmax,(trajectory_r[1]-x_min)/x_minmax))


plt.figure()
plt.ylim(-1, 15)
plt.xlim(-5, 5)
#plt.plot(trajectory[0,:],trajectory[1,:], '-oy')
plt.plot(trajectory_r[1,:],trajectory_r[0,:], '-og')

testing_X = []
testing_Y = []

for i in range(len(trajectory_n[0])-num_feature):
    testing_X.append(trajectory_n[:,i:i+num_feature])
    testing_Y.append(trajectory_n[:,i+num_feature])

#training_X, training_Y, dev_X, dev_Y, testing_X, testing_Y = read_data.aline_data('world_coordinate_inter_adjustedFrameID.csv', num_feature)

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
    plt.figure()
    plt.cla()
    plt.ylim(-1, 15)
    plt.xlim(-5, 5)
    plt.plot(trajectory_r[1,:],trajectory_r[0,:], '-og')
    plt.plot(prediction[1,:]*x_minmax+x_min,prediction[0,:]*y_minmax+y_min, '-or')

    plt.show()