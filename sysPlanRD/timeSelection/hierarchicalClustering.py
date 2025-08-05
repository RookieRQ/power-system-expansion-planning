import sysPlanRD.timeSelection.toolbox as toolbox
import sysPlanRD.timeMap.timeMap as timeMap
import numpy as np
import time


def _findMinLoc(matrix):
    """
    Find the location of the minimum value in a 2D matrix
    :param matrix: 2D matrix
    :return: row and column indices of the minimum value
    """
    # Convert the matrix to a NumPy array
    matrix = np.array(matrix)

    # Find the indices of the minimum value in the flattened array
    min_index = np.argmin(matrix)

    # Convert the flattened index to row and column indices
    rows, cols = np.unravel_index(min_index, matrix.shape)

    return rows, cols


# def _findMedoid(label, ds, NRD, weights):
#     medoid = np.zeros((NRD, ds.shape[1], ds.shape[2]))
#     for i in range(NRD):
#         # calculate the total distance between one sample and all the other samples in the same cluster
#         dist = 0
#         label_i = [j for j in range(label.shape[0]) if label[j] == i]
#         for a in range(weights[i] - 1):
#             for b in range(i + 1, weights[i]):
#                 dist += toolbox.distEclud(ds[label_i[a], :, :], ds[label_i[b], :, :])
#         medoid[i, :, :] = ds[label_i[np.argmin(dist)], :, :]
#     return medoid


def _findMedoid(ds):
    """
    Find the medoid of a day-based time set (day, feature, time)
    :param ds: day-based time set --- Numpy Array with format (day, feature, time)
    :return: the medoid of the day-based time set --- Numpy Array with format (1, feature, time)
    """
    dist = np.zeros(ds.shape[0])
    # calculate the distance between each sample
    for i in range(ds.shape[0]):
        for j in range(ds.shape[0]):
            if i != j:
                dist[i] += toolbox.distEclud(ds[i, :, :], ds[j, :, :])
    return ds[np.argmin(dist), :, :]


def hierarchicalCluster(ds, NRD,
                        prioritizedDays=None, extremeDays=None,
                        method='medoid',
                        map='clusterOneToOne',
                        binSize=10):
    """
    Perform hierarchical clustering on a day-based time set
    :param ds: day-based time set --- Numpy Array (day, feature, time)
    :param NRD: number of representative days
    :param prioritizedDays: input of high prioritized days, if None, all days have the same priority. High prioritized
                            days are preserved in the clustering process and are not merged to other clusters.
                            data format: pandas dataframe with the index - {'index', 'weight'}
    :param extremeDays: input of extreme days, if None, no extreme days are considered.
                        Extreme days are added as additional RDs after clustering. Therefore, the number of RDs
                        clustered is NRD - len(extremeDays).
                        --- pandas dataframe with the index - {'index', 'weight'}
    :param method: 'mean' or 'medoid'
    :param map: the mapping method, 'clusterOneToOne', 'optOneToOne' or 'LinearCombination'
    :param binSize: the number of bins for the duration curve estimation
    :return:
            RD: representative days information --- Pandas Dataframe ['RD_index', 'RD_weights', 'RTP_per_day']
            centroids: centroids of each cluster --- Numpy Array (rd_index, feature, time)
            mappedRD: the mapped time set between the original days and the representative days
                        --- pandas dataframe with format (od_index, rd_index)
            tsErrorResult: the time series error between the original days and the representative days
                        --- float
            dcErrorResult: the duration curve error between the original days and the representative days
                        --- float
    """
    if prioritizedDays is not None and extremeDays is not None:
        print('Both prioritizedDays and extremeDays are not None. Please only input one of them.')
        raise ValueError

    start_time = time.time()

    # reserving the input dataset
    ds_original = np.copy(ds)

    # If extreme days are provided, remove them from the original dataset and add them back after clustering
    if extremeDays is not None:
        # find the index of the extreme days and the non-extreme days
        extremeDayIndex = [i for i in extremeDays['index']]
        nonExtremeDayIndex = [i for i in range(ds.shape[0]) if i not in extremeDayIndex]
        # remove the extreme days from the original dataset and add them back after clustering
        ds_extreme = ds[extremeDayIndex, :, :]  # extract the extreme days
        ds = np.delete(ds, extremeDayIndex, axis=0)  # replace the original dataset with the non-extreme days

        # update the number of representative days selected by clustering
        NRD = NRD - len(extremeDayIndex)

    ns, nd, nt = ds.shape
    # initialize the centroids
    result_label = np.arange(ns, dtype=int)  # initialize the label of each cluster
    centroids = np.copy(ds)  # Each day is the initial centroid
    weights = np.ones(ns)  # initialize the weight of each cluster
    k = ns  # initialize the number of clusters

    # performing clustering
    while k > NRD:
        # calculate the distance between each sample and each centroid
        dist = np.ones((k, k)) * 1e10  # set the distance between the same cluster to a large number
        for i in range(k - 1):
            for j in range(i + 1, k):
                dist[i, j] = toolbox.distEclud(centroids[i, :, :], centroids[j, :, :]) * 2 * weights[i] * weights[j] / (
                        weights[i] + weights[j])

        # merge the two nearest clusters
        i_min, j_min = _findMinLoc(dist)
        if prioritizedDays is not None:
            prioritizedDayLabel = [result_label[i] for i in prioritizedDays['index']]
            if i_min in prioritizedDayLabel and j_min in prioritizedDayLabel:
                # if both clusters contain high prioritized days, merge the one with the larger weight
                location_i = prioritizedDayLabel.index(i_min)  # find the location of the first occurrence of i_min
                location_j = prioritizedDayLabel.index(j_min)  # find the location of the first occurrence of j_min
                if prioritizedDays['weight'][location_i] > prioritizedDays['weight'][location_j]:
                    result_label[result_label == j_min] = i_min
                    ds[result_label == i_min, :, :] = centroids[i_min, :, :]
                    # update the weights of prioritized days by merging the smaller weight to the larger weight
                    prioritizedDays.loc[location_j, 'weight'] = prioritizedDays.loc[location_i, 'weight']
                else:
                    # when j_min's weight is larger or equal to i_min's weight, merge i_min to j_min
                    result_label[result_label == i_min] = j_min
                    ds[result_label == j_min, :, :] = centroids[j_min, :, :]
                    # update the weights of prioritized days
                    prioritizedDays.loc[location_i, 'weight'] = prioritizedDays.loc[location_j, 'weight']

            elif i_min in prioritizedDayLabel and j_min not in prioritizedDayLabel:
                result_label[result_label == j_min] = i_min
                # make sure the high prioritized day is the centroid by updating all days
                # in the cluster to the high prioritized day i
                ds[result_label == i_min, :, :] = centroids[i_min, :, :]

            elif i_min not in prioritizedDayLabel and j_min in prioritizedDayLabel:
                result_label[result_label == i_min] = j_min
                # make sure the high prioritized day is the centroid by updating all days
                # in the cluster to the high prioritized day j
                ds[result_label == j_min, :, :] = centroids[j_min, :, :]

            else:
                result_label[result_label == j_min] = i_min
        else:
            result_label[result_label == j_min] = i_min

        # update the centroids
        centroids = np.zeros((k - 1, nd, nt))  # initialize the shrinked centroids with new order
        label_unique = np.unique(result_label)  # find the unique labels (#:k-1) and reorder the labels

        for i in range(k - 1):
            if method == 'mean':
                centroids[i, :, :] = np.mean(ds[result_label == label_unique[i], :, :], axis=0)
            elif method == 'medoid':
                centroids[i, :, :] = _findMedoid(ds[result_label == label_unique[i], :, :])

            # update the label of each sample
            result_label[result_label == label_unique[i]] = i

        # update the weights
        # Calculate the weights of each cluster
        weights = toolbox.weightCalculate(result_label, method='array')

        # update the number of clusters
        k -= 1

    # if extreme days are provided, add them back to the original dataset
    if extremeDays is not None:
        centroids = np.vstack((centroids, ds_extreme))  # add the extreme days to the centroids
        # update the result label
        result_label_nonextreme = np.copy(result_label)  # make a copy of the non-extreme days labels
        result_label = np.zeros(ns + len(extremeDayIndex), dtype=int)   # initialize the updated result label

        # add the extreme days labels to the result label
        for d in range(len(extremeDayIndex)):
            result_label[extremeDayIndex[d]] = NRD + d

        # recover the non-extreme days labels to the result label
        for d in range(ns):
            result_label[nonExtremeDayIndex[d]] = result_label_nonextreme[d]

        weights = toolbox.weightCalculate(result_label, method='array')  # update the weights

        # add the extreme days back to RDs, leading to the original NRD number of RDs
        NRD = NRD + len(extremeDayIndex)

    # generate the mapped time set between the original days and the representative days
    if map == 'clusterOneToOne':
        # combine the cluster weights and labels, weights are naturally acquired from the clustering process
        RD = toolbox.weightOutput(weights, NRD)
        mappedRD, tsErrorResult, dcErrorResult = timeMap.oneToOneMap(ds_original, centroids, RD,
                                                                     result_label, binSize=binSize)

    elif map == 'optOneToOne':
        mappedRD, tsErrorResult, dcErrorResult = timeMap.optTimeMap(ds_original, centroids,
                                                                    binSize=binSize, map='OneToOne')
        # for LinearCombination method, the RDs are generated in the mapping process
        weights = toolbox.weightCalculate(mappedRD.values, method='matrix')  # mappedRD is converted to Numpy Array
        RD = toolbox.weightOutput(weights, NRD)

    elif map == 'LinearCombination':
        mappedRD, tsErrorResult, dcErrorResult = timeMap.optTimeMap(ds_original, centroids,
                                                                    binSize=binSize, map='LinearCombination')

        # for LinearCombination method, the RDs are generated in the mapping process
        weights = toolbox.weightCalculate(mappedRD.values, method='matrix')  # mappedRD is converted to Numpy Array
        RD = toolbox.weightOutput(weights, NRD)
    else:
        raise ValueError('The input map method is not supported.')

    end_time = time.time()
    print('Hierarchical clustering time: ', end_time - start_time)

    return RD, centroids, mappedRD, tsErrorResult, dcErrorResult

# if __name__ == '__main__':
#     # test the hierarchical clustering algorithm
#     fileName = 'full_time_set'
#     ds = toolbox.loadDataSet(fileName) # load the day-based dataset
#     RD, centroids, mappedTimeSet = hierarchicalCluster(ds, 20)
#     print(RD)
#     print(RD.shape)
#     print(centroids)
#     clusteredDataTime = toolbox.timeBasedTransform(centroids)
#     toolbox.exportTSA(clusteredDataTime, RD, fileName='RepresentativeSet_hier')
