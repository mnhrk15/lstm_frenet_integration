# -*- coding: utf-8 -*-
"""
Created on Fri May 31 14:51:07 2019
@author: yansong
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import copy
import math
import cubic_spline
import prediction
import read_data

# Parameter
MAX_SPEED = 50.0 / 3.6  # 最大速度 [m/s]
MAX_ACCEL = 6.0  # 最大加速度 [m/ss]
MAX_CURVATURE = 1.0  # 最大曲率 [1/m]
MAX_ROAD_WIDTH = 3.5  # 道路上边缘 [m]
MIN_ROAD_WIDTH = -3.5  # 道路下边缘 [m]
D_ROAD_W = 1.0  # 道路宽度采样间隔 [m]
DT = 0.2  # Delta T [s]
MAXT = 5.0  # 最大预测时间 [s]
MINT = 4.0  # 最小预测时间 [s]
ROBOT_RADIUS = 2  # robot radius [m]

'''
************************************************************************************************************************************
多项式函数定义
************************************************************************************************************************************
'''
class quintic_polynomial:
    def __init__(self, xs, vxs, axs, xe, vxe, axe, T):
        # 计算五次多项式系数
        self.xs = xs
        self.vxs = vxs
        self.axs = axs
        self.xe = xe
        self.vxe = vxe
        self.axe = axe
        
        self.a0 = xs
        self.a1 = vxs
        self.a2 = axs/2.0
        
        A = np.array([[T**3, T**4, T**5],
                     [3 * T**2, 4 * T**3, 5 * T**4],
                     [6 * T, 12 * T**2, 20 * T**3]])
        b = np.array([xe - self.a0 - self.a1 * T - self.a2 * T**2,
                      vxe - self.a1 - 2 * self.a2 * T,
                      axe - 2 * self.a2])
        x=np.linalg.solve(A,b)
        
        self.a3=x[0]
        self.a4=x[1]
        self.a5=x[2]
    
    def calc_point(self,t):
        xt = self.a0 + self.a1 * t + self.a2 * t**2 + \
             self.a3 * t**3 + self.a4 * t**4 + self.a5 * t**5
        
        return xt
    
    def calc_first_derivative(self,t):
        xt = self.a1 + 2 * self.a2 * t + \
             3 * self.a3 * t**2 + 4 * self.a4 * t**3 + 5 * self.a5 * t**4
        
        return xt
    
    def calc_second_derivative(self,t):
        xt = 2 * self.a2 + 6 * self.a3 * t + 12 * self.a4 * t**2 + 20 * self.a5 * t**3
        
        return xt
    
    def calc_third_derivative(self,t):
        xt = 6 * self.a3 + 24 * self.a4 * t + 60 * self.a5 * t**2
        
        return xt


class quartic_polynomial:
    def __init__(self, xs, vxs, axs, vxe, axe, T):
        # 计算四次多项式系数
        self.xs = xs
        self.vxs = vxs
        self.axs = axs
        self.vxe = vxe
        self.axe = axe
        
        self.a0 = xs
        self.a1 = vxs
        self.a2 = axs/2.0
        
        A = np.array([[3 * T**2, 4 * T**3],
                     [6 * T, 12 * T**2]])
        b = np.array([vxe - self.a1 - 2 * self.a2 * T,
                      axe - 2 * self.a2])
        x = np.linalg.solve(A,b)
        
        self.a3 = x[0]
        self.a4 = x[1]
        
    def calc_point(self,t):
        xt = self.a0 + self.a1 * t + self.a2 * t**2 + \
             self.a3 * t**3 + self.a4 * t**4
        
        return xt
    
    def calc_first_derivative(self,t):
        xt = self.a1 + 2 * self.a2 * t + \
             3 * self.a3 * t**2 + 4 * self.a4 * t**3
        
        return xt
    
    def calc_second_derivative(self,t):
        xt = 2 * self.a2 + 6 * self.a3 * t + 12 * self.a4 * t**2
        
        return xt
    
    def calc_third_derivative(self,t):
        xt = 6 * self.a3 + 24 * self.a4 * t
        
        return xt


'''
************************************************************************************************************************************
定义路径集生成函数
************************************************************************************************************************************
'''
class Frenet_path:
    def __init__(self):
        self.t = []
        self.d = []
        self.d_d = []
        self.d_dd = []
        self.d_ddd = []
        self.s = []
        self.s_d = []
        self.s_dd = []
        self.s_ddd = []
        self.cd = 0.0
        self.cv = 0.0
        self.cf = 0.0
        
        self.x = []
        self.y = []
        self.yaw = []
        self.ds = []
        self.c = []

'''车速保持模式'''
def calc_frenet_paths(s0, c_speed, c_accl, c_d, c_d_d, c_d_dd):
    TARGET_SPEED = 10.0 / 3.6  # 目标速度（纵向车速保持） [m/s]
    D_T_S = 5.0 / 3.6  # 目标速度采样间隔 [m/s]
    N_S_SAMPLE = 1  # sampling number of target speed
    
    # 损失函数权重
    KJ = 1.0
    KT = 1.0
    KD = 1.0
    KDLAT = 2.0
    KLAT = 1.0
    KLON = 1.0
    
    frenet_paths = []
    
    # 采样，并对每一份目标配置生成轨迹
    for di in np.arange(MIN_ROAD_WIDTH, MAX_ROAD_WIDTH, D_ROAD_W):
        
        # 横向动作规划
        for Ti in np.arange(MINT, MAXT, DT):
            fp = Frenet_path()
            # 计算出关于目标配制di，Ti的横向多项式
            lat_qp = quintic_polynomial(c_d, c_d_d, c_d_dd, di, 0.0, 0.0, Ti)
            
            fp.t = [t for t in np.arange(0.0, Ti, DT)]
            fp.d = [lat_qp.calc_point(t) for t in fp.t]
            fp.d_d = [lat_qp.calc_first_derivative(t) for t in fp.t]
            fp.d_dd = [lat_qp.calc_second_derivative(t) for t in fp.t]
            fp.d_ddd = [lat_qp.calc_third_derivative(t) for t in fp.t]
            
            # 纵向速度规划（速度保持)
            for tv in np.arange(TARGET_SPEED - D_T_S * N_S_SAMPLE, TARGET_SPEED + D_T_S * N_S_SAMPLE, D_T_S):
                tfp = copy.deepcopy(fp)
                lon_qp = quartic_polynomial(s0, c_speed, c_accl, tv, 0.0, Ti)
                tfp.s = [lon_qp.calc_point(t) for t in fp.t]
                tfp.s_d = [lon_qp.calc_first_derivative(t) for t in fp.t]
                tfp.s_dd = [lon_qp.calc_second_derivative(t) for t in fp.t]
                tfp.s_ddd = [lon_qp.calc_third_derivative(t) for t in fp.t]
                
                Jp = sum(np.power(tfp.d_ddd, 2))  # square of jerk
                Js = sum(np.power(tfp.s_ddd, 2))  # square of jerk
                
                # square of diff from target speed
                ds = (TARGET_SPEED - tfp.s_d[-1])**2
                # 横向损失函数
                tfp.cd = KJ * Jp + KT * Ti + KDLAT * tfp.d[-1]**2
                # 纵向损失函数
                tfp.cv = KJ * Js + KT * Ti + KD * ds
                # 总损失函数
                tfp.cf = KLAT * tfp.cd + KLON * tfp.cv
                
                frenet_paths.append(tfp)
    
    return frenet_paths

'''停车模式'''
def calc_frenet_paths_stop(s0, c_speed, c_accl, c_d, c_d_d, c_d_dd, s_target): 
    frenet_paths = []
    
    TARGET_S=s_target
    N_Stop_SAMPLE=1
    D_S=0.5
    
    # 损失函数权重
    KJ = 1.0
    KT = 1.0
    KD = 0.5
    KLAT = 0.5
    KLON = 1.0
    
    # 采样，并对每一份目标配置生成轨迹
    for di in np.arange(MIN_ROAD_WIDTH, MAX_ROAD_WIDTH, D_ROAD_W):
        
        # 横向动作规划
        for Ti in np.arange(MINT, MAXT, DT):
            fp = Frenet_path()
            # 计算出关于目标配制di，Ti的横向多项式
            lat_qp = quintic_polynomial(c_d, c_d_d, c_d_dd, di, 0.0, 0.0, Ti)
            
            fp.t = [t for t in np.arange(0.0, Ti, DT)]
            fp.d = [lat_qp.calc_point(t) for t in fp.t]
            fp.d_d = [lat_qp.calc_first_derivative(t) for t in fp.t]
            fp.d_dd = [lat_qp.calc_second_derivative(t) for t in fp.t]
            fp.d_ddd = [lat_qp.calc_third_derivative(t) for t in fp.t]
            
            # 纵向速度规划（停车)
            for ts in np.arange(TARGET_S - D_S * N_Stop_SAMPLE, TARGET_S + D_S * N_Stop_SAMPLE, D_S):
                tfp = copy.deepcopy(fp)
                lon_qp = quintic_polynomial(s0, c_speed, c_accl, ts, 0.0, 0.0, Ti)
                tfp.s = [lon_qp.calc_point(t) for t in fp.t]
                tfp.s_d = [lon_qp.calc_first_derivative(t) for t in fp.t]
                tfp.s_dd = [lon_qp.calc_second_derivative(t) for t in fp.t]
                tfp.s_ddd = [lon_qp.calc_third_derivative(t) for t in fp.t]
                
                Jp = sum(np.power(tfp.d_ddd, 2))  # square of jerk
                Js = sum(np.power(tfp.s_ddd, 2))  # square of jerk
                
                # square of diff from target speed
                ds = (TARGET_S - tfp.s[-1])**2
                # 横向损失函数
                tfp.cd = KJ * Jp + KT * Ti + KD * tfp.d[-1]**2
                # 纵向损失函数
                tfp.cv = KJ * Js + KT * Ti + KD * ds
                # 总损失函数
                tfp.cf = KLAT * tfp.cd + KLON * tfp.cv
                
                frenet_paths.append(tfp)
    
    return frenet_paths

'''frenet坐标转全局坐标'''
def calc_global_paths(fplist, csp):
    for fp in fplist:
        
        # 计算全局位置
        for i in range(len(fp.s)):
            ix, iy = csp.calc_position(fp.s[i])
            if ix is None:
                break
            iyaw = csp.calc_yaw(fp.s[i])
            di = fp.d[i]
            fx = ix + di * math.cos(iyaw + math.pi / 2.0)
            fy = iy + di * math.sin(iyaw + math.pi / 2.0)
            fp.x.append(fx)
            fp.y.append(fy)
            
        # calc yaw and ds
        for i in range(len(fp.x)-1):
            dx = fp.x[i+1]-fp.x[i]
            dy = fp.y[i+1]-fp.y[i]
            fp.yaw.append(math.atan2(dy,dx))
            fp.ds.append(math.sqrt(dx**2 + dy**2))
        

        
        fp.yaw.append(fp.yaw[-1])
        fp.ds.append(fp.ds[-1])
        
        # calc curvature
        for i in range(len(fp.yaw) - 1):
            fp.c.append((fp.yaw[i+1] - fp.yaw[i]) / fp.ds[i])
        
    return fplist

'''
************************************************************************************************************************************
定义约束检测函数
************************************************************************************************************************************
'''
def check_collision(fp, ob, time):
    #print("fp.x长度为%d"%len(fp.x))
    #print("fp.y长度为%d"%len(fp.y))
    for pdt in ob:
        d = [((ix - pdt[1,int(time/0.2)])**2 + (iy - pdt[0,int(time/0.2)])**2) 
             for (ix, iy) in zip(fp.x, fp.y)]        
        collision = any([di <= ROBOT_RADIUS for di in d])
        
        if collision:
            return False        
        
        '''
        #增加预测
        
        #检测点与轨迹的碰撞
        time1 = time + 0.5
        d1 = [((ix - ob[i,0]-ob[i,2]*time1)**2 + (iy - ob[i,1]-ob[i,3]*time1)**2) 
             for (ix, iy) in zip(fp.x, fp.y)]
        collision1 = any([di <= ROBOT_RADIUS for di in d1])        
        if collision1:
            return False
        
        time2 = time + 1
        d2 = [((ix - ob[i,0]-ob[i,2]*time2)**2 + (iy - ob[i,1]-ob[i,3]*time2)**2) 
             for (ix, iy) in zip(fp.x, fp.y)]
        collision2 = any([di <= ROBOT_RADIUS for di in d2])
        if collision2:
            return False
        
        time3 = time + 1.5
        d3 = [((ix - ob[i,0]-ob[i,2]*time3)**2 + (iy - ob[i,1]-ob[i,3]*time3)**2) 
             for (ix, iy) in zip(fp.x, fp.y)]
        collision3 = any([di <= ROBOT_RADIUS for di in d3])
        if collision3:
            return False

        time4 = time + 2.0
        d4 = [((ix - ob[i,0]-ob[i,2]*time4)**2 + (iy - ob[i,1]-ob[i,3]*time4)**2) 
             for (ix, iy) in zip(fp.x, fp.y)]
        collision4 = any([di <= ROBOT_RADIUS for di in d4])
        if collision4:
            return False
        
        
        # 只检测点与点的碰撞
        time1 = time + 1
        pred_len=min(len(fp.x)-1,5)
        d1 = (fp.x[pred_len] - ob[i,0]-ob[i,2]*time1)**2 + (fp.y[pred_len] - ob[i,1]-ob[i,3]*time1)**2
        collision1 = (d1 <= ROBOT_RADIUS)
        if collision1:
            return False        
        
        time2 = time + 2
        pred_len=min(len(fp.x)-1,10)
        d2 = (fp.x[pred_len] - ob[i,0]-ob[i,2]*time2)**2 + (fp.y[pred_len] - ob[i,1]-ob[i,3]*time2)**2
        collision2 = (d2 <= ROBOT_RADIUS)
        if collision2:
            return False
        '''

    return True


def check_paths(fplist, ob, time):
    okind = []
    for i in range(len(fplist)):
        if any([v > MAX_SPEED or v < 0 for v in fplist[i].s_d]):  #最大速度检查
            continue
        elif any([abs(a) > MAX_ACCEL for a in fplist[i].s_dd]):  #最大加速度检查
            continue
        elif any([abs(c) > MAX_CURVATURE for c in fplist[i].c]):  #最大曲率检查
            continue
        elif not check_collision(fplist[i], ob, time):
            continue
        
        okind.append(i)
    
    return [fplist[i] for i in okind]

# 停车模式约束检查
def check_stop_paths(fplist, ob, time):
    okind = []
    for i in range(len(fplist)):
        if any([v > MAX_SPEED or v < 0 for v in fplist[i].s_d]):  #最大速度检查
            continue
        elif any([abs(a) > MAX_ACCEL for a in fplist[i].s_dd]):  #最大加速度检查
            continue
        elif any([abs(c) > MAX_CURVATURE for c in fplist[i].c]):  #最大曲率检查
            continue
        
        okind.append(i)
    
    return [fplist[i] for i in okind]

'''
************************************************************************************************************************************
定义最优路径生成函数
************************************************************************************************************************************
'''
def frenet_optimal_planning(csp, s0, c_speed, c_accl, c_d, c_d_d, c_d_dd, ob, preds, time, s_target):    
    fplist = calc_frenet_paths(s0, c_speed, c_accl, c_d, c_d_d, c_d_dd)
    fplist = calc_global_paths(fplist, csp)
    fplist = check_paths(fplist, ob, time)
    stop_sign=False

    # 初始化mincost为正无穷，找到最小损失轨迹
    mincost = float("inf")
    bestpath = None
    for fp in fplist:
        if mincost >= fp.cf:
            mincost = fp.cf
            bestpath = fp
    
    # 当自车与行人距离小于3.5m且距离在减小时自动切换到停车模式
    # 将自车与各个障碍物在当前和下一时刻与障碍物的最小距离保存到列表dmin和dnmin中
    dmin = []
    dnmin = []
    
    if bestpath!=None:
        for i in range(len(ob)):
            pdt = ob[i]
            pred = preds[i]
            
            index = int(time/0.2) #当前时间对应的行人轨迹点索引
            if time<0.8:
                y_next = pdt[0,index+1]
                x_next = pdt[1,index+1]
            else:
                y_next = pred[0,index-5]
                x_next = pred[1,index-5]
            
            d = [((ix - pdt[1,index])**2 + (iy - pdt[0,index])**2) 
                 for (ix, iy) in zip(bestpath.x, bestpath.y)]
            dn = [((ix - x_next)**2 + (iy - y_next)**2) 
                 for (ix, iy) in zip(bestpath.x, bestpath.y)] #下一时刻距离预测            
            dmin.append(min(d))
            dnmin.append(min(dn))
    
    if bestpath==None or any([d<4 and dn<d for (d,dn) in zip(dmin,dnmin)]):
        stop_sign=True
        fplist = calc_frenet_paths_stop(s0, c_speed, c_accl, c_d, c_d_d, c_d_dd, s_target)
        fplist = calc_global_paths(fplist, csp)
        mincost = float("inf")
        bestpath = None
        for fp in fplist:
            if mincost >= fp.cf:
                mincost = fp.cf
                bestpath = fp
        fplist = check_stop_paths(fplist, ob, time) #暂时没法保证停车路径不碰撞，因为行人运动模拟不够完善    
    
    
    return bestpath, stop_sign


'''
************************************************************************************************************************************
定义参考线及道路边缘计算函数
************************************************************************************************************************************
'''
def generate_target_course(x,y):
    csp = cubic_spline.Spline2D(x,y)  # 根据输入的x,y生成cubic_spline.Spline2D类的实例csp（即含有一系列属性和函数的样条曲线）
    s = np.arange(0, csp.s[-1],0.1)  # csp.s为上一步中生成的s序列，对s进行插值，得到插值后的新s序列
    
    rx, ry, ryaw, rk, xr, yr, xl, yl = [], [], [], [], [], [], [], []
    #插值生成的s用于计算坐标，曲率等
    for i_s in s:
        ix, iy = csp.calc_position(i_s)
        
        #路线边缘
        yaw = csp.calc_yaw(i_s)
        ixr = ix + MIN_ROAD_WIDTH * math.cos(yaw + math.pi / 2.0)
        iyr = iy + MIN_ROAD_WIDTH * math.sin(yaw + math.pi / 2.0)
        ixl = ix + MAX_ROAD_WIDTH * math.cos(yaw + math.pi / 2.0)
        iyl = iy + MAX_ROAD_WIDTH * math.sin(yaw + math.pi / 2.0)       
        xr.append(ixr)
        yr.append(iyr)
        xl.append(ixl)
        yl.append(iyl)  
        
        rx.append(ix)
        ry.append(iy)
        ryaw.append(csp.calc_yaw(i_s))
        rk.append(csp.calc_curvature(i_s))

    return rx, ry, ryaw, rk, csp, xr, yr, xl, yl

'''
************************************************************************************************************************************
主函数，动态环境循环规划
************************************************************************************************************************************
'''
def main():

    # 路线
    wx = [14.71, 14.71, 14.71, 14.71, 14.71, 14.71, 14.71,  14.71,  15.71,  16.77]
    wy = [3.82,  5.32,  6.82,  8.32,  9.82,  11.32, 12.32,  14.32,  17.00,  19.63]
    
    # 生成行人轨迹
    #新版 ob=[pd1,pd2,...,pdn]-->pd=array([[x1,x2,...,xk],[y1,y2,...yk]])
    ob=read_data.preprocess('intersection13新.csv')
    
    #生成预测轨迹
    preds = []
    for pdt in ob:
        preds.append(prediction.predict(pdt))
    
    tx, ty, tyaw, tc, csp, xr, yr, xl, yl = generate_target_course(wx, wy)

    
    # 初始状态
    s0 = 0.0
    c_speed = 2.0
    c_accl = 0
    
    c_d = 0.0
    c_d_d = 0.0
    c_d_dd = 0.0
    
    time = 0
    s_target = s0 + 1
    
    t_record=[time]
    s_record=[s0]
    d_record=[c_d]
    vs_record=[c_speed]
    x_record=[s0]
    y_record=[c_d]    
    
    
    #area = 20
    
    for i in range(500):
        path, stop_sign = frenet_optimal_planning(csp, s0, c_speed, c_accl, c_d, c_d_d, c_d_dd, ob, preds, time, s_target)
        
        if c_speed==0 and path.s_d[1]==0:
            t_record.append(time)
            s_record.append(s0)
            d_record.append(c_d)
            vs_record.append(c_speed)
            x_record.append(s0)
            y_record.append(c_d)
            time+=path.t[1]
            continue
            
        s0 = path.s[1]
        c_accl = path.s_dd[1]
        c_speed = path.s_d[1]
        c_d = path.d[1]
        c_d_d = path.d_d[1]
        c_d_dd = path.d_dd[1]
        
        t_record.append(time)
        s_record.append(s0)
        d_record.append(c_d)
        vs_record.append(c_speed)
        x_record.append(path.x[1])
        y_record.append(path.y[1])        
        
        
        if stop_sign==False: 
            s_target = s0 + 1 #停车模式目标位置，进入停车模式后自动锁定不变

        if stop_sign==True and s0>s_target:
            s_target = s0 + 0.5 #若没有成功停车，适当增加刹车距离
        
        time+=path.t[1]             
        
        if np.hypot(path.x[1] - tx[-1], path.y[1] - ty[-1])<=1.5:
            print('到达目标')
            break
        
        plt.figure()
        plt.cla()
        plt.plot(tx, ty, '--r')
        plt.plot(xr, yr, 'r')  # 绘制路径边缘
        plt.plot(xl, yl, 'r')  # 绘制路径边缘
        for pdt in ob:
            plt.plot(pdt[1,i], pdt[0,i], 'ob')
        plt.plot(path.x[1:], path.y[1:], '-og',ms=4)
        plt.plot(path.x[1], path.y[1], '>k',ms=10)

        plt.xlim(0, 25)
        plt.ylim(5, 20)
        plt.title('speed[km/h]:'+str(c_speed * 3.6)[0:4])
        plt.grid(True)
        plt.savefig('%s.png'%i)
        plt.pause(0.0001)
        
    all_data = {'t':t_record,'x':x_record,'y':y_record,'v_s':vs_record}    
    pf = pd.DataFrame(data=all_data,  columns=all_data.keys())
    pf.to_csv("./record.csv", encoding="utf-8-sig", index=False)

if __name__=='__main__':
    main()