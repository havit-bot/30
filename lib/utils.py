import os
import numpy as np
import torch
import torch.utils.data
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from .metrics import masked_mape_np
from scipy.sparse.linalg import eigs
from .metrics import masked_mape_np, masked_mae, masked_mse, masked_rmse, masked_mae_test, masked_rmse_test


def re_normalization(x, mean, std):
    x = x * std + mean
    return x


def max_min_normalization(x, _max, _min):
    x = 1. * (x - _min)/(_max - _min)
    x = x * 2. - 1.
    return x


def re_max_min_normalization(x, _max, _min):
    x = (x + 1.) / 2.
    x = 1. * x * (_max - _min) + _min
    return x


def get_adjacency_matrix(distance_df_filename, num_of_vertices, id_filename=None):
    '''
    Parameters
    ----------
    distance_df_filename: str, path of the csv file contains edges information
    num_of_vertices: int, the number of vertices
    Returns
    ----------
    A: np.ndarray, adjacency matrix
    '''
    if 'npy' in distance_df_filename:
        adj_mx = np.load(distance_df_filename)
        return adj_mx, None
    else:
        import csv
        A = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                     dtype=np.float32)
        distaneA = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                            dtype=np.float32)

        # Check if id_filename exists before trying to use it
        if id_filename and os.path.exists(id_filename):
            print(f"Using ID mapping file: {id_filename}")
            with open(id_filename, 'r') as f:
                id_dict = {int(i): idx for idx, i in enumerate(f.read().strip().split('\n'))}

            with open(distance_df_filename, 'r') as f:
                f.readline()
                reader = csv.reader(f)
                for row in reader:
                    if len(row) != 3:
                        continue
                    i, j, distance = int(row[0]), int(row[1]), float(row[2])
                    A[id_dict[i], id_dict[j]] = 1
                    distaneA[id_dict[i], id_dict[j]] = distance
            return A, distaneA
        else:
            if id_filename and not os.path.exists(id_filename):
                print(f"Warning: ID file {id_filename} not found. Using direct node indices.")
            
            with open(distance_df_filename, 'r') as f:
                f.readline()
                reader = csv.reader(f)
                for row in reader:
                    if len(row) != 3:
                        continue
                    i, j, distance = int(row[0]), int(row[1]), float(row[2])
                    A[i, j] = 1
                    distaneA[i, j] = distance
            return A, distaneA


def scaled_Laplacian(W):
    '''
    compute \tilde{L}
    Parameters
    ----------
    W: np.ndarray, shape is (N, N), N is the num of vertices
    Returns
    ----------
    scaled_Laplacian: np.ndarray, shape (N, N)
    '''
    assert W.shape[0] == W.shape[1]
    D = np.diag(np.sum(W, axis=1))
    L = D - W
    lambda_max = eigs(L, k=1, which='LR')[0].real
    return (2 * L) / lambda_max - np.identity(W.shape[0])


def cheb_polynomial(L_tilde, K):
    '''
    compute a list of chebyshev polynomials from T_0 to T_{K-1}
    Parameters
    ----------
    L_tilde: scaled Laplacian, np.ndarray, shape (N, N)
    K: the maximum order of chebyshev polynomials
    Returns
    ----------
    cheb_polynomials: list(np.ndarray), length: K, from T_0 to T_{K-1}
    '''
    N = L_tilde.shape[0]
    cheb_polynomials = [np.identity(N), L_tilde.copy()]
    for i in range(2, K):
        cheb_polynomials.append(2 * L_tilde * cheb_polynomials[i - 1] - cheb_polynomials[i - 2])
    return cheb_polynomials


def load_graphdata_channel1(graph_signal_matrix_filename, num_of_hours, num_of_days, num_of_weeks, DEVICE, batch_size, shuffle=True):
    '''
    加载ASTGCN数据，3:1训练/测试划分
    
    :param graph_signal_matrix_filename: str
    :param num_of_hours: int (30分钟设为1)
    :param num_of_days: int
    :param num_of_weeks: int
    :param DEVICE: torch device
    :param batch_size: int
    :return: train_loader, train_target_tensor, test_loader, test_target_tensor, mean, std
    '''

    file = os.path.basename(graph_signal_matrix_filename).split('.')[0]
    dirpath = os.path.dirname(graph_signal_matrix_filename)
    filename = os.path.join(dirpath,
                            file + '_r' + str(num_of_hours) + '_d' + str(num_of_days) + '_w' + str(num_of_weeks)) + '_astcgn'

    print('加载文件:', filename + '.npz')
    
    if not os.path.exists(filename + '.npz'):
        print(f"文件 {filename}.npz 不存在。请先运行 prepareData.py")
        raise FileNotFoundError(f"预处理数据文件未找到: {filename}.npz")

    file_data = np.load(filename + '.npz')
    
    # 加载训练数据
    train_x = file_data['train_x']  # (B, N, F, T)
    train_x = train_x[:, :, 0:1, :]  # 只使用第一个特征通道
    train_target = file_data['train_target']  # (B, N, T)

    # 加载测试数据
    test_x = file_data['test_x']
    test_x = test_x[:, :, 0:1, :]
    test_target = file_data['test_target']

    # 加载归一化统计量
    mean = file_data['mean'][:, :, 0:1, :]  # (1, 1, 1, 1)
    std = file_data['std'][:, :, 0:1, :]  # (1, 1, 1, 1)

    # 创建训练数据加载器
    train_x_tensor = torch.from_numpy(train_x).type(torch.FloatTensor).to(DEVICE)  # (B, N, F, T)
    train_target_tensor = torch.from_numpy(train_target).type(torch.FloatTensor).to(DEVICE)  # (B, N, T)
    train_dataset = torch.utils.data.TensorDataset(train_x_tensor, train_target_tensor)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)

    # 创建测试数据加载器
    test_x_tensor = torch.from_numpy(test_x).type(torch.FloatTensor).to(DEVICE)  # (B, N, F, T)
    test_target_tensor = torch.from_numpy(test_target).type(torch.FloatTensor).to(DEVICE)  # (B, N, T)
    test_dataset = torch.utils.data.TensorDataset(test_x_tensor, test_target_tensor)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 打印数据形状
    print('=== 数据形状 ===')
    print('训练集:', train_x_tensor.size(), train_target_tensor.size())
    print('测试集:', test_x_tensor.size(), test_target_tensor.size())
    print('均值形状:', mean.shape)
    print('标准差形状:', std.shape)

    return train_loader, train_target_tensor, test_loader, test_target_tensor, mean, std


def evaluate_on_test_mstgcn(net, test_loader, test_target_tensor, sw, epoch, _mean, _std, metric_method, missing_value, prefix='test'):
    '''
    在测试集上评估模型并记录到TensorBoard
    
    :param net: model
    :param test_loader: torch.utils.data.utils.DataLoader
    :param test_target_tensor: torch.tensor (B, N_nodes, T_output)
    :param sw: tensorboardX.SummaryWriter
    :param epoch: int, current epoch
    :param _mean: (1, 1, 1, 1)
    :param _std: (1, 1, 1, 1)
    :param metric_method: str, 'mask' or 'unmask'
    :param missing_value: float, missing value identifier
    :param prefix: str, prefix for metric names in tensorboard
    '''
    net.train(False)  # 设置为评估模式

    with torch.no_grad():
        test_loader_length = len(test_loader)
        test_target_tensor = test_target_tensor.cpu().numpy()
        prediction = []

        for batch_index, batch_data in enumerate(test_loader):
            encoder_inputs, labels = batch_data
            outputs = net(encoder_inputs)
            prediction.append(outputs.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print(f'预测测试集批次 {batch_index + 1} / {test_loader_length}')

        prediction = np.concatenate(prediction, 0)
        prediction_length = prediction.shape[2]

        # 计算每个时间步的指标
        print(f'\n=== {prefix.upper()} 结果 (Epoch {epoch}) ===')
        step_metrics = []
        
        for i in range(prediction_length):
            assert test_target_tensor.shape[0] == prediction.shape[0]
            
            if metric_method == 'mask':
                mae = masked_mae_test(test_target_tensor[:, :, i], prediction[:, :, i], missing_value)
                rmse = masked_rmse_test(test_target_tensor[:, :, i], prediction[:, :, i], missing_value)
                mape = masked_mape_np(test_target_tensor[:, :, i], prediction[:, :, i], missing_value)
            else:
                mae = mean_absolute_error(test_target_tensor[:, :, i], prediction[:, :, i])
                rmse = mean_squared_error(test_target_tensor[:, :, i], prediction[:, :, i]) ** 0.5
                mape = masked_mape_np(test_target_tensor[:, :, i], prediction[:, :, i], 0)
            
            step_metrics.append({'mae': mae, 'rmse': rmse, 'mape': mape})
            print(f'步骤 {i+1}: MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape * 100:.2f}%')
            
            if sw:
                sw.add_scalar(f'{prefix}_MAE_step_{i+1}', mae, epoch)
                sw.add_scalar(f'{prefix}_RMSE_step_{i+1}', rmse, epoch)
                sw.add_scalar(f'{prefix}_MAPE_step_{i+1}', mape * 100, epoch)

        # 计算整体指标
        if metric_method == 'mask':
            overall_mae = masked_mae_test(test_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), missing_value)
            overall_rmse = masked_rmse_test(test_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), missing_value)
            overall_mape = masked_mape_np(test_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), missing_value)
        else:
            overall_mae = mean_absolute_error(test_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1))
            overall_rmse = mean_squared_error(test_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1)) ** 0.5
            overall_mape = masked_mape_np(test_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0)
            
        print(f'\n整体指标:')
        print(f'MAE: {overall_mae:.4f}')
        print(f'RMSE: {overall_rmse:.4f}')
        print(f'MAPE: {overall_mape * 100:.2f}%')
        
        # 计算3个时间段的平均指标（5分钟、30分钟、60分钟）
        if prediction_length == 12:  # 12个5分钟步骤
            # 前15分钟（步骤1-3）
            mae_15min = np.mean([step_metrics[i]['mae'] for i in range(3)])
            rmse_15min = np.mean([step_metrics[i]['rmse'] for i in range(3)])
            mape_15min = np.mean([step_metrics[i]['mape'] for i in range(3)])
            
            # 前30分钟（步骤1-6）
            mae_30min = np.mean([step_metrics[i]['mae'] for i in range(6)])
            rmse_30min = np.mean([step_metrics[i]['rmse'] for i in range(6)])
            mape_30min = np.mean([step_metrics[i]['mape'] for i in range(6)])
            
            # 全部60分钟（步骤1-12）
            mae_60min = overall_mae
            rmse_60min = overall_rmse
            mape_60min = overall_mape
            
            print(f'\n时间段平均指标:')
            print(f'15分钟: MAE={mae_15min:.4f}, RMSE={rmse_15min:.4f}, MAPE={mape_15min*100:.2f}%')
            print(f'30分钟: MAE={mae_30min:.4f}, RMSE={rmse_30min:.4f}, MAPE={mape_30min*100:.2f}%')
            print(f'60分钟: MAE={mae_60min:.4f}, RMSE={rmse_60min:.4f}, MAPE={mape_60min*100:.2f}%')
            
            if sw:
                sw.add_scalar(f'{prefix}_MAE_15min', mae_15min, epoch)
                sw.add_scalar(f'{prefix}_RMSE_15min', rmse_15min, epoch)
                sw.add_scalar(f'{prefix}_MAPE_15min', mape_15min * 100, epoch)
                
                sw.add_scalar(f'{prefix}_MAE_30min', mae_30min, epoch)
                sw.add_scalar(f'{prefix}_RMSE_30min', rmse_30min, epoch)
                sw.add_scalar(f'{prefix}_MAPE_30min', mape_30min * 100, epoch)
                
                sw.add_scalar(f'{prefix}_MAE_60min', mae_60min, epoch)
                sw.add_scalar(f'{prefix}_RMSE_60min', rmse_60min, epoch)
                sw.add_scalar(f'{prefix}_MAPE_60min', mape_60min * 100, epoch)
        
        if sw:
            sw.add_scalar(f'{prefix}_MAE_overall', overall_mae, epoch)
            sw.add_scalar(f'{prefix}_RMSE_overall', overall_rmse, epoch)
            sw.add_scalar(f'{prefix}_MAPE_overall', overall_mape * 100, epoch)
        
        return overall_mae, overall_rmse, overall_mape


def predict_and_save_results_mstgcn(net, data_loader, data_target_tensor, global_step, metric_method, _mean, _std, params_path, type):
    '''
    Make predictions and save results
    '''
    net.train(False)

    with torch.no_grad():
        data_target_tensor = data_target_tensor.cpu().numpy()
        loader_length = len(data_loader)
        prediction = []
        input = []

        for batch_index, batch_data in enumerate(data_loader):
            encoder_inputs, labels = batch_data
            input.append(encoder_inputs[:, :, 0:1].cpu().numpy())
            outputs = net(encoder_inputs)
            prediction.append(outputs.detach().cpu().numpy())

            if batch_index % 100 == 0:
                print(f'Predicting batch {batch_index + 1} / {loader_length}')

        input = np.concatenate(input, 0)
        input = re_normalization(input, _mean, _std)
        prediction = np.concatenate(prediction, 0)

        print('Input shape:', input.shape)
        print('Prediction shape:', prediction.shape)
        print('Target shape:', data_target_tensor.shape)
        
        output_filename = os.path.join(params_path, f'output_epoch_{global_step}_{type}')
        np.savez(output_filename, input=input, prediction=prediction, data_target_tensor=data_target_tensor)
        print(f'Results saved to: {output_filename}.npz')

        # Calculate metrics
        excel_list = []
        prediction_length = prediction.shape[2]

        print(f'\n=== Final {type.capitalize()} Results ===')
        for i in range(prediction_length):
            if metric_method == 'mask':
                mae = masked_mae_test(data_target_tensor[:, :, i], prediction[:, :, i], 0.0)
                rmse = masked_rmse_test(data_target_tensor[:, :, i], prediction[:, :, i], 0.0)
                mape = masked_mape_np(data_target_tensor[:, :, i], prediction[:, :, i], 0)
            else:
                mae = mean_absolute_error(data_target_tensor[:, :, i], prediction[:, :, i])
                rmse = mean_squared_error(data_target_tensor[:, :, i], prediction[:, :, i]) ** 0.5
                mape = masked_mape_np(data_target_tensor[:, :, i], prediction[:, :, i], 0)
            
            print(f'Step {i+1}: MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape * 100:.2f}%')
            excel_list.extend([mae, rmse, mape])

        # Overall metrics
        if metric_method == 'mask':
            mae = masked_mae_test(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0.0)
            rmse = masked_rmse_test(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0.0)
            mape = masked_mape_np(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0)
        else:
            mae = mean_absolute_error(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1))
            rmse = mean_squared_error(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1)) ** 0.5
            mape = masked_mape_np(data_target_tensor.reshape(-1, 1), prediction.reshape(-1, 1), 0)
        
        print(f'\nOverall: MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape * 100:.2f}%')
        excel_list.extend([mae, rmse, mape])
        
        return excel_list