import numpy as np
import pandas as pd


def loadDataSet(fileName):
    """
    Load the time-based dataset from excel file and transform it to day-based dataset
    :param fileName: excel file name of the time-based dataset
    :return: data: day-based dataset format numpy array with indices (RD_index, features, RTP_index)
    """
    # todo: the reading of the excel file is hard coded
    rtp_info = pd.read_excel(f'{fileName}.xlsx', sheet_name='RTP_info')  # load and RES information
    rd_info = pd.read_excel(f'{fileName}.xlsx', sheet_name='RD_info')  # RD weights and RTP per day
    rtp_info = dayBasedTransform(rtp_info)  # transform the time-based dataset to day-based dataset
    return rtp_info, rd_info


def dayBasedTransform(data):
    """
    Transform the data from time-based to day-based
    :param data: Original time-based dataset
            --- Pandas DataFrame with columns ['RD_index', 'RTP_index', 'Load_factor', 'Wind_factor']
    :return: data_days: Transformed day-based dataset --- Numpy Array with foramt (RD_index, features, RTP_index)
    """
    nFeature = 2  # 2 features: load and wind
    dataDays = np.zeros((data['RD_index'][data.shape[0] - 1] + 1, nFeature, 25))  # todo: all 24 hours are considered
    for i in range(data['RD_index'].shape[0]):
        dataDays[int(data['RD_index'][i]), 0, int(data['RTP_index'][i])] = data['Load_factor'][i]
        dataDays[int(data['RD_index'][i]), 1, int(data['RTP_index'][i])] = data['Wind_factor'][i]

    return dataDays


def timeBasedTransform(dataDays):
    """
    Transform the data from day-based to time-based for output
    :param dataDays: Transformed day-based dataset --- Numpy Array with foramt (RD_index, features, RTP_index)
    :return: dataTime: Time-based dataset
                --- Pandas DataFrame with columns ['RD_index', 'RTP_index', 'Load_factor', 'Wind_factor', 'Duration']
    """
    dataTimeList = []
    # fixme: the duration is set to 1 for all data except the last one, varying duration is not supported
    duration = 1
    for i in range(dataDays.shape[0]):
        for j in range(dataDays.shape[2]):
            if j == 24:
                dataTimeList.append([i, j, dataDays[i, 0, j], dataDays[i, 1, j], 0])
            else:
                dataTimeList.append([i, j, dataDays[i, 0, j], dataDays[i, 1, j], duration])

    dataTime = pd.DataFrame(dataTimeList, columns=['RD_index', 'RTP_index', 'Load_factor', 'Wind_factor', 'Duration'])

    return dataTime


def distEclud(x, y):
    return np.sum((x - y) ** 2)


def weightCalculate(clusterLabel, method):
    """
    Calculate the weight of each RD based on the cluster label array or matrix
    :param clusterLabel: numpy array or matrix of the cluster label
                        --- Numpy Array dimension of (od_index, 1) or (od_index, rd_index)
    :param method: two options are available: 'matrix' and 'array'.
                    'matrix' is used for the mapped label matrix,
                    'array' is used for the one-one mapped label array
    :return: the weight of each RD --- 1-D Numpy Array with index of (rd_index)
    """
    if method == 'array':
        weight = np.zeros(np.unique(clusterLabel).shape[0])
        for i in range(len(weight)):
            weight[i] = np.sum(clusterLabel == i)
    elif method == 'matrix':
        weight = np.zeros(clusterLabel.shape[1])
        for i in range(len(weight)):
            weight[i] = np.sum(clusterLabel[:, i])
    else:
        raise ValueError('The method is not supported!')
    return weight


def weightOutput(weight, nrd):
    """
    Formulation of the 'RD_info' sheet information in the output excel file
    :param weight: weight of each RD --- Numpy Array dimension of (rd_index, 1)
    :param nrd: number of representative days --- int
    :return: RD: 'RD_info' sheet information --- Pandas Dataframe ['RD_index', 'RD_weights', 'RTP_per_day']
    """
    # todo: add the changing RTP_per_day column after RTP selection
    duration = np.ones(nrd) * 25  # all 24 hours are considered

    RD = np.vstack((np.arange(nrd), weight))
    RD = np.vstack((RD, duration)).T
    RD = pd.DataFrame(RD, columns=['RD_index', 'RD_weights', 'RTP_per_day'])

    return RD


def exportTSA(clusteredDataTime, weights, mappedRDs, fileName='RepresentativeSet'):
    """
    Export the clustered time-based dataset to excel file
    :param clusteredDataTime: Clustered time-based dataset
            --- Pandas DataFrame with columns ['RD_index', 'RTP_index', 'Load_factor', 'Wind_factor', 'Duration']
    :param weights: The weight of each RD --- Pandas dataframe (rd_index, 1)
    :param mappedRDs: The mapped original days with RDs --- Pandas dataframe dimension of (od_index, rd_index)
    :param fileName: The name of the output excel file
    :return: None
    """
    with pd.ExcelWriter(f'{fileName}.xlsx') as writer:
        clusteredDataTime.to_excel(writer, 'RTP_info', index=False)
        weights.to_excel(writer, 'RD_info', index=False)
        mappedRDs.to_excel(writer, 'RD_mapping', index=False)
    return


def flattenData(data):
    """
    Flatten the multi-dimensional features of the dataset to one dimension for sk-learn clustering use
    :param data: Original dataset
    :return: dataFlatten: Flattened dataset
    """
    ns, nd, nt = data.shape
    dataFlatten = np.zeros((ns, nd * nt))
    for i in range(ns):
        dataFlatten[i, :] = data[i, :, :].flatten()
    return dataFlatten


def formatFitData(fileName, timeStep):
    """
    This function is used to format the time series data for the piecewise linear optimization model
    :param fileName: the name of the file that contains the original time series data in one column
    :param timeStep: the number of time steps in each time series
    :return:
    """
    dataframe = pd.read_excel(f'{fileName}.xlsx')
    timeSeries = dataframe.values

    numTimeSeries = int(timeSeries.shape[0] / timeStep)
    timeSeries_new = np.zeros((numTimeSeries * (timeStep + 1), timeSeries.shape[1]))

    for d in range(numTimeSeries):
        for t in range(timeStep):
            timeSeries_new[d * (timeStep + 1) + t] = timeSeries[d * timeStep + t]

        if d < numTimeSeries - 1:
            timeSeries_new[(d + 1) * (timeStep + 1) - 1] = timeSeries[(d + 1) * timeStep]
        elif d == numTimeSeries - 1:
            timeSeries_new[(d + 1) * (timeStep + 1) - 1] = timeSeries[
                0]  # the last time series is the same as the first one
        else:
            raise ValueError('Error in formatting the time series data')

    dataframe_new = pd.DataFrame(data=timeSeries_new, columns=dataframe.columns)

    with pd.ExcelWriter('timeSet_standardized.xlsx') as writer:
        dataframe_new.to_excel(writer, index=False)

    return