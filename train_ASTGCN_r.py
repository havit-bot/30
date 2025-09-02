#!/usr/bin/env python
# coding: utf-8
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from time import time
import shutil
import argparse
import configparser
from model.ASTGCN_r import make_model
from lib.utils import load_graphdata_channel1, get_adjacency_matrix, evaluate_on_test_mstgcn, predict_and_save_results_mstgcn
from tensorboardX import SummaryWriter
from lib.metrics import masked_mape_np, masked_mae, masked_mse, masked_rmse


parser = argparse.ArgumentParser()
parser.add_argument("--config", default='configurations/PEMS04_astgcn.conf', type=str,
                    help="configuration file path")
args = parser.parse_args()
config = configparser.ConfigParser()
print('Read configuration file: %s' % (args.config))
config.read(args.config)
data_config = config['Data']
training_config = config['Training']

adj_filename = data_config['adj_filename']
graph_signal_matrix_filename = data_config['graph_signal_matrix_filename']
if config.has_option('Data', 'id_filename'):
    id_filename = data_config['id_filename']
else:
    id_filename = None

num_of_vertices = int(data_config['num_of_vertices'])
points_per_hour = int(data_config['points_per_hour'])
num_for_predict = int(data_config['num_for_predict'])
dataset_name = data_config['dataset_name']

# 使用30分钟历史数据
num_of_hours = 1  # 1 * 30分钟 = 30分钟历史数据
num_of_days = 0
num_of_weeks = 0

# 计算输入长度（30分钟的数据点数）
len_input = int(points_per_hour * 0.5)  # 30分钟数据点

print(f"\n=== 配置信息 ===")
print(f"使用 {num_of_hours * 30} 分钟的历史数据")
print(f"输入长度（数据点）: {len_input}")
print(f"每小时数据点: {points_per_hour}")
print(f"预测未来点数: {num_for_predict}")

model_name = training_config['model_name']

ctx = training_config['ctx']
os.environ["CUDA_VISIBLE_DEVICES"] = ctx
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda:0' if USE_CUDA else 'cpu')
print("设备:", DEVICE)

learning_rate = float(training_config['learning_rate'])
epochs = int(training_config['epochs'])
start_epoch = int(training_config['start_epoch'])
batch_size = int(training_config['batch_size'])

# 模型超参数
time_strides = num_of_hours if num_of_hours > 0 else 1
nb_chev_filter = int(training_config['nb_chev_filter'])
nb_time_filter = int(training_config['nb_time_filter'])
in_channels = int(training_config['in_channels'])
nb_block = int(training_config['nb_block'])
K = int(training_config['K'])
loss_function = training_config['loss_function']
metric_method = training_config['metric_method']
missing_value = float(training_config['missing_value'])

folder_dir = '%s_h%dd%dw%d_channel%d_%e_30min' % (model_name, num_of_hours, num_of_days, num_of_weeks, in_channels, learning_rate)
print('文件夹路径:', folder_dir)
params_path = os.path.join('experiments', dataset_name, folder_dir)
print('参数保存路径:', params_path)

# 加载数据（3:1划分）
print("\n加载数据（3:1 训练/测试划分）...")
train_loader, train_target_tensor, test_loader, test_target_tensor, _mean, _std = load_graphdata_channel1(
    graph_signal_matrix_filename, num_of_hours,
    num_of_days, num_of_weeks, DEVICE, batch_size)

adj_mx, distance_mx = get_adjacency_matrix(adj_filename, num_of_vertices, id_filename)

# 创建模型
net = make_model(DEVICE, nb_block, in_channels, K, nb_chev_filter, nb_time_filter, time_strides, adj_mx,
                 num_for_predict, len_input, num_of_vertices)


def train_main():
    if (start_epoch == 0) and (not os.path.exists(params_path)):
        os.makedirs(params_path)
        print('创建参数目录 %s' % (params_path))
    elif (start_epoch == 0) and (os.path.exists(params_path)):
        shutil.rmtree(params_path)
        os.makedirs(params_path)
        print('删除旧目录并创建新参数目录 %s' % (params_path))
    elif (start_epoch > 0) and (os.path.exists(params_path)):
        print('从参数目录继续训练 %s' % (params_path))
    else:
        raise SystemExit('模型类型错误！')

    print('\n=== 模型配置 ===')
    print('设备:', DEVICE)
    print('输入通道数:', in_channels)
    print('块数量:', nb_block)
    print('Chebyshev滤波器数:', nb_chev_filter)
    print('时间滤波器数:', nb_time_filter)
    print('时间步长:', time_strides)
    print('批次大小:', batch_size)
    print('起始epoch:', start_epoch)
    print('总epochs:', epochs)
    print('输入长度（30分钟历史）:', len_input)
    print('预测长度:', num_for_predict)
    print('学习率:', learning_rate)
    print('损失函数:', loss_function)
    print('评估方法:', metric_method)
    
    # 设置损失函数
    masked_flag = 0
    criterion = nn.L1Loss().to(DEVICE)
    criterion_masked = masked_mae
    
    if loss_function == 'masked_mse':
        criterion_masked = masked_mse
        masked_flag = 1
    elif loss_function == 'masked_mae':
        criterion_masked = masked_mae
        masked_flag = 1
    elif loss_function == 'mae':
        criterion = nn.L1Loss().to(DEVICE)
        masked_flag = 0
    elif loss_function == 'mse':
        criterion = nn.MSELoss().to(DEVICE)
        masked_flag = 0
    
    print('使用掩码损失:', bool(masked_flag))
        
    optimizer = optim.Adam(net.parameters(), lr=learning_rate)
    sw = SummaryWriter(logdir=params_path, flush_secs=5)
    
    print('\n=== 模型架构 ===')
    print(net)

    print('\n=== 模型参数 ===')
    total_param = 0
    for param_tensor in net.state_dict():
        print(param_tensor, '\t', net.state_dict()[param_tensor].size())
        total_param += np.prod(net.state_dict()[param_tensor].size())
    print('总参数量:', total_param)

    global_step = 0
    start_time = time()

    if start_epoch > 0:
        params_filename = os.path.join(params_path, 'epoch_%s.params' % start_epoch)
        net.load_state_dict(torch.load(params_filename))
        print('起始epoch:', start_epoch)
        print('加载权重:', params_filename)

    # 训练循环
    print('\n=== 开始训练 ===')
    train_losses = []
    
    for epoch in range(start_epoch, epochs):
        # 训练阶段
        net.train()
        epoch_loss = 0
        batch_count = 0
        
        print(f'\n--- 训练 Epoch {epoch}/{epochs-1} ---')
        for batch_index, batch_data in enumerate(train_loader):
            encoder_inputs, labels = batch_data

            optimizer.zero_grad()
            outputs = net(encoder_inputs)

            if masked_flag:
                loss = criterion_masked(outputs, labels, missing_value)
            else:
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            training_loss = loss.item()
            epoch_loss += training_loss
            batch_count += 1

            global_step += 1
            sw.add_scalar('training_loss', training_loss, global_step)

            if global_step % 100 == 0:
                print('全局步数: %s, 训练损失: %.4f, 时间: %.2fs' % (global_step, training_loss, time() - start_time))

        # 记录平均epoch损失
        avg_epoch_loss = epoch_loss / batch_count
        train_losses.append(avg_epoch_loss)
        sw.add_scalar('train_epoch_loss', avg_epoch_loss, epoch)
        print('Epoch %s, 平均训练损失: %.4f' % (epoch, avg_epoch_loss))
        
        # 每10个epoch保存一次模型
        if epoch % 10 == 0 or epoch == epochs - 1:
            params_filename = os.path.join(params_path, 'epoch_%s.params' % epoch)
            torch.save(net.state_dict(), params_filename)
            print(f'保存模型参数到: {params_filename}')
        
        # 每个epoch在测试集上评估（用于完整监控训练过程）
        print(f'\n--- 在测试集上评估（Epoch {epoch}）---')
        evaluate_on_test_mstgcn(net, test_loader, test_target_tensor, sw, epoch, _mean, _std, metric_method, missing_value, prefix='monitor')

    print('\n=== 训练完成 ===')
    print(f'训练了 {epochs} 个epochs')
    
    # 使用最后的模型进行最终测试
    print('\n=== 最终测试结果（使用最后的模型）===')
    params_filename = os.path.join(params_path, 'epoch_%s.params' % (epochs-1))
    net.load_state_dict(torch.load(params_filename))
    print('加载最终模型 epoch:', epochs-1)
    
    # 最终测试评估
    evaluate_on_test_mstgcn(net, test_loader, test_target_tensor, sw, epochs, _mean, _std, metric_method, missing_value, prefix='final_test')
    
    # 保存预测结果
    predict_main(epochs-1, test_loader, test_target_tensor, metric_method, _mean, _std, 'test')
    
    # 在TensorBoard中记录训练损失曲线
    for i, loss in enumerate(train_losses):
        sw.add_scalar('train_loss_curve', loss, i)
    
    sw.close()


def predict_main(global_step, data_loader, data_target_tensor, metric_method, _mean, _std, type):
    '''
    生成并保存预测结果
    '''
    params_filename = os.path.join(params_path, 'epoch_%s.params' % global_step)
    print('\n加载权重:', params_filename)

    net.load_state_dict(torch.load(params_filename))
    results = predict_and_save_results_mstgcn(net, data_loader, data_target_tensor, global_step, 
                                              metric_method, _mean, _std, params_path, type)
    
    return results


if __name__ == "__main__":
    print("="*60)
    print("ASTGCN 训练脚本 - 规范版本")
    print("使用30分钟历史数据")
    print("数据划分: 75% 训练, 25% 测试")
    print("无验证集，使用固定epoch数训练")
    print("="*60)
    
    train_main()
    
    print("\n" + "="*60)
    print("训练成功完成！")
    print("结果保存在:", params_path)
    print("查看TensorBoard日志:")
    print(f"tensorboard --logdir {params_path}")
    print("="*60)