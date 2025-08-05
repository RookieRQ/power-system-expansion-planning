# imports
import numpy as np
import sysPlanRD.timeMap.timeMap as timeMap
import sysPlanRD.timeSelection as ts


def recluster(ds, RD_old, centroids_old, mappedRD_matrix_old, issueCluster, n_cluster, method='medoid'):
    """
    Further cluster the issue cluster into n_cluster clusters with corresponding centroids
    :param ds: day-based original time set: Numpy array (OD_index, features, RTP_index)
    :param RD_old: representative days information before reclustering
            --- Pandas DataFrame ('RD_index', 'RD_weights', 'RTP_per_day')
    :param centroids_old: the selected representative days before reclustering
            --- Numpy array (RD_index, features, RTP_index)
    :param mappedRD_matrix_old: the mapping matrix before reclustering
            --- Numpy array (OD_index, RD_index)
    :param issueCluster: the index of the cluster that needs to be further clustered --- int
    :param n_cluster: the number of clusters for the issue cluster --- int
    :param method: the centroid selection method --- 'medoid' or 'mean'
    :return:
            RD_new: the new representative days information after reclustering
            --- Pandas DataFrame ('RD_index', 'RD_weights', 'RTP_per_day')
            centroids_new: the new representative days after reclustering
            --- Numpy array (RD_index, features, RTP_index)
            mappedRD_matrix_new: the new mapping matrix after reclustering
            --- Numpy array (OD_index, RD_index)
    """
    RD_new = RD_old.copy()
    centroids_new = np.zeros((centroids_old.shape[0] + n_cluster - 1, centroids_old.shape[1], centroids_old.shape[2]))

    # the original days in the issue cluster
    mappedRD_array_old = timeMap.arrayMap(mappedRD_matrix_old)
    mappedRD_array_new = mappedRD_array_old.copy()

    add_index = np.where(mappedRD_array_old == issueCluster)[0]
    ds_add = ds[add_index, :, :]

    (RD_add, centroids_add, mappedRD_matrix_add,
     ts_error, dc_error) = ts.hierarchicalClustering.hierarchicalCluster(ds_add,
                                                                         n_cluster,
                                                                         method=method)

    # update the RD set
    # replace the issue cluster with the first cluster in the new RD set
    RD_new['RD_weights'][issueCluster] = RD_add['RD_weights'][0]
    RD_add['RD_index'][0] = issueCluster
    # for the rest clusters, add the index at the end of the original RD set
    for i in range(1, n_cluster):
        RD_add['RD_index'][i] = RD_old.shape[0] - 1 + i
        RD_new.loc[RD_old.shape[0] - 1 + i] = RD_add.loc[i]

    # update the centroids
    for i in range(centroids_new.shape[0]):
        if i == issueCluster:
            centroids_new[i, :, :] = centroids_add[0, :, :]
        elif i >= centroids_old.shape[0]:   # the new added centroids
            centroids_new[i, :, :] = centroids_add[i - centroids_old.shape[0] + 1, :, :]
        else:
            centroids_new[i, :, :] = centroids_old[i, :, :]

    # update the mapping matrix
    # assign the new RD index to the original mapping result
    mappedRD_array_add = timeMap.arrayMap(mappedRD_matrix_add)

    for i in range(mappedRD_array_add.shape[0]):
        if mappedRD_array_add[i] != 0:
            mappedRD_array_new[add_index[i]] = mappedRD_array_add[i] + RD_old.shape[0] - 1

    mappedRD_matrix_new, tsErrorResult, dcErrorResult = timeMap.oneToOneMap(ds, centroids_new, RD_new,
                                                                            mappedRD_array_new)

    return RD_new, centroids_new, mappedRD_matrix_new, tsErrorResult, dcErrorResult


