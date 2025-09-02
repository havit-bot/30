import os
import numpy as np
import argparse
import configparser


def search_data(sequence_length, num_of_depend, label_start_idx,
                num_for_predict, units, points_per_hour):
    '''
    Parameters
    ----------
    sequence_length: int, length of all history data
    num_of_depend: int,
    label_start_idx: int, the first index of predicting target
    num_for_predict: int, the number of points will be predicted for each sample
    units: float, week: 7 * 24, day: 24, recent(0.5 for 30min): 0.5
    points_per_hour: int, number of points per hour, depends on data
    Returns
    ----------
    list[(start_idx, end_idx)]
    '''

    if points_per_hour < 0:
        raise ValueError("points_per_hour should be greater than 0!")

    if label_start_idx + num_for_predict > sequence_length:
        return None

    x_idx = []
    for i in range(1, num_of_depend + 1):
        start_idx = label_start_idx - int(points_per_hour * units * i)
        end_idx = start_idx + num_for_predict
        if start_idx >= 0:
            x_idx.append((start_idx, end_idx))
        else:
            return None

    if len(x_idx) != num_of_depend:
        return None

    return x_idx[::-1]


def get_sample_indices(data_sequence, num_of_weeks, num_of_days, num_of_hours,
                       label_start_idx, num_for_predict, points_per_hour=12, len_input=None):
    '''
    Parameters
    ----------
    data_sequence: np.ndarray
                   shape is (sequence_length, num_of_vertices, num_of_features)
    num_of_weeks, num_of_days, num_of_hours: int
    label_start_idx: int, the first index of predicting target
    num_for_predict: int,
                     the number of points will be predicted for each sample
    points_per_hour: int, default 12, number of points per hour
    len_input: int, number of timesteps for input (default None uses num_for_predict)
    Returns
    ----------
    week_sample: np.ndarray
                 shape is (num_of_weeks * points_per_hour,
                           num_of_vertices, num_of_features)
    day_sample: np.ndarray
                 shape is (num_of_days * points_per_hour,
                           num_of_vertices, num_of_features)
    hour_sample: np.ndarray
                 shape is (num_of_hours * points_per_hour // 2,
                           num_of_vertices, num_of_features)
    target: np.ndarray
            shape is (num_for_predict, num_of_vertices, num_of_features)
    '''
    week_sample, day_sample, hour_sample = None, None, None
    
    # Use len_input for input sequence length if specified
    input_length = len_input if len_input is not None else num_for_predict

    if label_start_idx + num_for_predict > data_sequence.shape[0]:
        return week_sample, day_sample, hour_sample, None

    if num_of_weeks > 0:
        week_indices = search_data(data_sequence.shape[0], num_of_weeks,
                                   label_start_idx, input_length,
                                   7 * 24, points_per_hour)
        if not week_indices:
            return None, None, None, None

        week_sample = np.concatenate([data_sequence[i: j]
                                      for i, j in week_indices], axis=0)

    if num_of_days > 0:
        day_indices = search_data(data_sequence.shape[0], num_of_days,
                                  label_start_idx, input_length,
                                  24, points_per_hour)
        if not day_indices:
            return None, None, None, None

        day_sample = np.concatenate([data_sequence[i: j]
                                     for i, j in day_indices], axis=0)

    if num_of_hours > 0:
        # For 30 minutes of history, we get 6 points directly
        # Start from label_start_idx - 6 to label_start_idx
        start_idx = label_start_idx - input_length
        if start_idx >= 0:
            hour_sample = data_sequence[start_idx: label_start_idx]
        else:
            return None, None, None, None

    target = data_sequence[label_start_idx: label_start_idx + num_for_predict]

    return week_sample, day_sample, hour_sample, target


def read_and_generate_dataset(graph_signal_matrix_filename,
                              num_of_weeks, num_of_days,
                              num_of_hours, num_for_predict,
                              points_per_hour=12, save=False, len_input=None):
    '''
    Parameters
    ----------
    graph_signal_matrix_filename: str, path of graph signal matrix file
    num_of_weeks, num_of_days, num_of_hours: int
    num_for_predict: int
    points_per_hour: int, default 12, depends on data
    len_input: int, number of input timesteps (if None, uses num_for_predict)

    Returns
    ----------
    feature: np.ndarray,
             shape is (num_of_samples, num_of_depend * points_per_hour,
                       num_of_vertices, num_of_features)
    target: np.ndarray,
            shape is (num_of_samples, num_of_vertices, num_for_predict)
    '''
    data_seq = np.load(graph_signal_matrix_filename)['data']  # (sequence_length, num_of_vertices, num_of_features)

    # Calculate input length (30 minutes = 6 timesteps when points_per_hour=12)
    if len_input is None:
        len_input = num_for_predict
    
    print(f"Using input length: {len_input} timesteps")

    all_samples = []
    for idx in range(data_seq.shape[0]):
        sample = get_sample_indices(data_seq, num_of_weeks, num_of_days,
                                    num_of_hours, idx, num_for_predict,
                                    points_per_hour, len_input)
        if ((sample[0] is None) and (sample[1] is None) and (sample[2] is None)):
            continue

        week_sample, day_sample, hour_sample, target = sample

        sample = []

        if num_of_weeks > 0:
            week_sample = np.expand_dims(week_sample, axis=0).transpose((0, 2, 3, 1))  # (1,N,F,T)
            sample.append(week_sample)

        if num_of_days > 0:
            day_sample = np.expand_dims(day_sample, axis=0).transpose((0, 2, 3, 1))  # (1,N,F,T)
            sample.append(day_sample)

        if num_of_hours > 0:
            hour_sample = np.expand_dims(hour_sample, axis=0).transpose((0, 2, 3, 1))  # (1,N,F,T)
            sample.append(hour_sample)

        target = np.expand_dims(target, axis=0).transpose((0, 2, 3, 1))[:, :, 0, :]  # (1,N,T)
        sample.append(target)

        time_sample = np.expand_dims(np.array([idx]), axis=0)  # (1,1)
        sample.append(time_sample)

        all_samples.append(sample)

    # Split data with 3:1 ratio (75% training, 25% testing)
    split_line = int(len(all_samples) * 0.75)
    
    print(f"Total samples: {len(all_samples)}")
    print(f"Training samples: {split_line}")
    print(f"Testing samples: {len(all_samples) - split_line}")

    training_set = [np.concatenate(i, axis=0)
                    for i in zip(*all_samples[:split_line])]
    testing_set = [np.concatenate(i, axis=0)
                   for i in zip(*all_samples[split_line:])]

    train_x = np.concatenate(training_set[:-2], axis=-1)  # (B,N,F,T')
    test_x = np.concatenate(testing_set[:-2], axis=-1)

    train_target = training_set[-2]  # (B,N,T)
    test_target = testing_set[-2]

    train_timestamp = training_set[-1]  # (B,1)
    test_timestamp = testing_set[-1]

    (stats, train_x_norm, test_x_norm) = normalization(train_x, test_x)

    all_data = {
        'train': {
            'x': train_x_norm,
            'target': train_target,
            'timestamp': train_timestamp,
        },
        'test': {
            'x': test_x_norm,
            'target': test_target,
            'timestamp': test_timestamp,
        },
        'stats': {
            '_mean': stats['_mean'],
            '_std': stats['_std'],
        }
    }
    
    print('\n=== Dataset Statistics ===')
    print('Train x shape:', all_data['train']['x'].shape)
    print('Train target shape:', all_data['train']['target'].shape)
    print('Train timestamp shape:', all_data['train']['timestamp'].shape)
    print()
    print('Test x shape:', all_data['test']['x'].shape)
    print('Test target shape:', all_data['test']['target'].shape)
    print('Test timestamp shape:', all_data['test']['timestamp'].shape)
    print()
    print('Train data mean shape:', stats['_mean'].shape)
    print('Train data std shape:', stats['_std'].shape)

    if save:
        file = os.path.basename(graph_signal_matrix_filename).split('.')[0]
        dirpath = os.path.dirname(graph_signal_matrix_filename)
        filename = os.path.join(dirpath, file + '_r' + str(num_of_hours) + '_d' + str(num_of_days) + '_w' + str(num_of_weeks)) + '_astcgn'
        print('Saving preprocessed data to:', filename)
        np.savez_compressed(filename,
                            train_x=all_data['train']['x'], 
                            train_target=all_data['train']['target'],
                            train_timestamp=all_data['train']['timestamp'],
                            test_x=all_data['test']['x'], 
                            test_target=all_data['test']['target'],
                            test_timestamp=all_data['test']['timestamp'],
                            mean=all_data['stats']['_mean'], 
                            std=all_data['stats']['_std']
                            )
    return all_data


def normalization(train, test):
    '''
    Parameters
    ----------
    train, test: np.ndarray (B,N,F,T)
    Returns
    ----------
    stats: dict, two keys: mean and std
    train_norm, test_norm: np.ndarray,
                            shape is the same as original
    '''

    assert train.shape[1:] == test.shape[1:]  # ensure the num of nodes is the same
    mean = train.mean(axis=(0,1,3), keepdims=True)
    std = train.std(axis=(0,1,3), keepdims=True)
    print('Mean shape:', mean.shape)
    print('Std shape:', std.shape)

    def normalize(x):
        return (x - mean) / std

    train_norm = normalize(train)
    test_norm = normalize(test)

    return {'_mean': mean, '_std': std}, train_norm, test_norm


if __name__ == "__main__":
    # Parse configuration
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
    
    # Use 1 for 30 minutes of history (0.5 hour * 1 = 30 minutes)
    num_of_hours = 1  # This represents 30 minutes of recent history
    num_of_days = 0
    num_of_weeks = 0
    
    # Calculate input length for 30 minutes
    len_input = int(points_per_hour * 0.5)  # 6 timesteps for 30 minutes when points_per_hour=12
    
    print(f"\n=== Data Preparation Settings ===")
    print(f"Using {num_of_hours * 30} minutes of historical data")
    print(f"Input length: {len_input} timesteps")
    print(f"Points per hour: {points_per_hour}")
    print(f"Predicting {num_for_predict} future points")
    
    # Load and prepare dataset
    data = np.load(graph_signal_matrix_filename)
    print('Original data shape:', data['data'].shape)

    all_data = read_and_generate_dataset(
        graph_signal_matrix_filename, 
        num_of_weeks, 
        num_of_days, 
        num_of_hours, 
        num_for_predict, 
        points_per_hour=points_per_hour, 
        save=True,
        len_input=len_input  # Pass the 30-minute input length
    )