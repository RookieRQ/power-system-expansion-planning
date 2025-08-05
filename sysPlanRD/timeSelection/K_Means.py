import sysPlanRD.timeSelection.toolbox as toolbox
import sysPlanRD.timeMap.timeMap as timeMap
import numpy as np
import time


def kmeansCluster(ds, NRD, map='OneToOne', binSize=10, timer=True):
    """
    K-means clustering algorithm based on the Euclidean distance
    :param ds: input dataset - ndarray(ns, nd, nt), where ns is the number of samples,
                                                          nd is the number of dimensions for each sample,
                                                          nt is the number of time steps for each sample
    :param NRD: number of clusters
    :param map: three options are available for RD mapping: 'clusterOneToOne', 'optOneToOne' and 'LinearCombination'
    :param binSize: number of bins for the duration curve
    :param timer: print the running time if True
    :return: RD: representative days information --- Pandas Dataframe ['RD_index', 'RD_weights', 'RTP_per_day']
             centroids: centroids of each cluster --- Numpy Array (rd_index, feature, time)
             mappedRD: the mapped time set between the original days and the representative days
                        --- pandas dataframe with format (od_index, rd_index)
    """
    start_time = time.time()

    ns, nd, nt = ds.shape
    # initialize the centroids
    result_label = np.zeros(ns, dtype=int)
    # Set a specific seed for reproducibility
    np.random.seed(42)
    centroids = ds[np.random.choice(np.arange(ns), NRD, replace=False), :, :]

    # initialize clustering
    clusterChange = True
    while clusterChange:
        clusterChange = False
        # calculate the distance between each sample and each centroid
        dist = np.zeros((ns, NRD))
        for i in range(ns):
            for j in range(NRD):
                dist[i, j] = toolbox.distEclud(ds[i, :, :], centroids[j, :, :])

        # assign each sample to the nearest centroid
        index_min = np.argmin(dist, axis=1)
        if (index_min != result_label).any():
            clusterChange = True

        result_label[:] = index_min[:]
        # update the centroids
        for i in range(NRD):
            centroids[i, :, :] = np.mean(ds[result_label == i, :, :], axis=0)

    # Calculate the weights of each cluster
    weights = toolbox.weightCalculate(result_label, method='array')

    # combine the cluster weights and labels
    RD = toolbox.weightOutput(weights, NRD)

    # generate the mapped time set between the original days and the representative days
    if map == 'clusterOneToOne':
        mappedRD = timeMap.oneToOneMap(ds, centroids, RD, result_label, binSize=binSize)
    elif map == 'optOneToOne':
        mappedRD = timeMap.optTimeMap(ds, centroids, binSize=binSize, map=map)
    elif map == 'LinearCombination':
        mappedRD = timeMap.optTimeMap(ds, centroids, binSize=binSize, map=map)
    else:
        raise ValueError('Invalid map method')

    end_time = time.time()
    if timer:
        print('K-means clustering time: ', end_time - start_time)

    return RD, centroids, mappedRD


# if __name__ == '__main__':
#     # test the K-means clustering algorithm
#     fileName = 'full_time_set'
#     ds = toolbox.loadDataSet(fileName) # load the day-based dataset
#     RD, centroids, mappedTimeSet = kmeansCluster(ds, 20)
#     print(RD)
#     print(RD.shape)
#     print(centroids)
#     clusteredDataTime = toolbox.timeBasedTransform(centroids)
#     toolbox.exportTSA(clusteredDataTime, RD, fileName='RepresentativeSet_kmeans')
