# imports
import numpy as np
import pandas as pd
import sysPlanRD.timeSelection.durationCurve as dc
import time
import pyomo.environ as pyo


# Clustering based mapping
def oneToOneMap(ds, centroids, RD, mappedRD_array, binSize=10):
    """
    This function is used to map the original day-based time set to the representative days
    :param ds: the original day-based time set --- Numpy Array with format (day, feature, time)
    :param centroids: the centroid of the representative days --- Numpy Array with format (RD_index, feature, time)
    :param RD: the information of the representative days
            --- Pandas dataframe with format ['RD_index', 'RD_weights', 'RTP_per_day']
    :param mappedRD_array: the one-one mapping array --- Numpy Array with format (OD_index, indicator)
    :param binSize: the number of bins for the duration curve estimation --- int
    :return: mappedRD: the mapped matrix of representative days --- Pandas dataframe with format (OD_index, RD_index)
             tsErrorResult: the error of the time-series data estimation --- float
             dcErrorResult: the error of the duration curve estimation --- float
    """
    # One to one mapping
    mappedRD_numpyMatrix = np.zeros((ds.shape[0], RD.shape[0]))
    for i in range(ds.shape[0]):
        mappedRD_numpyMatrix[i, int(mappedRD_array[i])] = 1

    refDCset = dc.calRefDC(ds, binSize=binSize)  # (feature, binSize)
    aggDCset = dc.dcEstimate(centroids, binSize=binSize)  # (feature, binSize, RD_index)

    # Calculate the mismatch between the original day-based time set and the representative days based set
    tsErrorResult, dcErrorResult = mismatchCompute(ds, centroids, mappedRD_numpyMatrix,
                                                   refDCset, aggDCset,
                                                   RD['RD_weights'].values)

    mappedRD = pd.DataFrame(data=mappedRD_numpyMatrix)

    return mappedRD, tsErrorResult, dcErrorResult


def arrayMap(mappedRD_matrix):
    """
    This function is used to generate the one-one mapping array from the cluster label matrix.
    NOT APPLIED FOR LinearCombination METHOD!!!
    :param mappedRD_matrix: Pandas dataframe with dimension (original day index, RD index)
    :return: mappedRD_array: (original day index, 1)
    """
    mappedRD_matrix = mappedRD_matrix.values
    mappedRD_array = np.zeros(mappedRD_matrix.shape[0])
    for i in range(mappedRD_matrix.shape[0]):
        for j in range(mappedRD_matrix.shape[1]):
            if mappedRD_matrix[i, j] == 1:
                mappedRD_array[i] = j

    return mappedRD_array


def optTimeMap(ds, centroids, binSize=10, map='LinearCombination', timer=True):
    """
    This function is used to map the original day-based time set to the representative days
    :param ds: the original day-based time set --- Numpy Array with format (day, feature, time)
    :param centroids: the centroids of the representative days --- Numpy Array with format (RD_index, feature, time)
    :param binSize: the number of bins for the duration curve estimation --- int
    :param map: the mapping method --- String
    :param timer: the timer for the mapping process --- Boolean
    :return: mappedRD: the mapped matrix of representative days --- Pandas dataframe with dimension (OD_index, RD_index)
             tsErrorResult: the error of the time-series data estimation --- float
             dcErrorResult: the error of the duration curve estimation --- float
    """

    # optimal representative days re-orderer (RR)
    # set up the timer
    start_time = time.time()

    # Create the optimization model
    model = pyo.ConcreteModel()

    # convert the numpy array of day-based time set to lists
    ds_dict = dict()
    for od in range(ds.shape[0]):
        for f in range(ds.shape[1]):
            for t in range(ds.shape[2]):
                ds_dict[(od, f, t)] = ds[od, f, t]

    rd_dict = dict()
    for rd in range(centroids.shape[0]):
        for f in range(centroids.shape[1]):
            for t in range(centroids.shape[2]):
                rd_dict[(rd, f, t)] = centroids[rd, f, t]

    # Model parameter building up: wind and load profiles
    # Index Set: originial day index and representative day index
    model.od_set = pyo.RangeSet(0, ds.shape[0] - 1)
    model.rd_set = pyo.RangeSet(0, centroids.shape[0] - 1)
    model.feature_set = pyo.RangeSet(0, ds.shape[1] - 1)
    # todo: the varying RTP per day is not supported, all 24 hours are considered
    model.rtp_max_set = pyo.RangeSet(0, ds.shape[2] - 1)
    # Parameter: the features for the original and representative days
    model.od_feature = pyo.Param(model.od_set * model.feature_set * model.rtp_max_set, initialize=ds_dict)
    model.rd_feature = pyo.Param(model.rd_set * model.feature_set * model.rtp_max_set, initialize=rd_dict)

    # Define the reference duration curve and the duration curve matrix
    model.bin_set = pyo.RangeSet(0, binSize - 1)

    refDCset = dc.calRefDC(ds, binSize=binSize)  # (feature, binSize)
    aggDCset = dc.dcEstimate(centroids, binSize=binSize)  # (feature, binSize, RD_index)

    refDCdict = dict()
    aggDCdict = dict()
    for f in model.feature_set:
        for b in model.bin_set:
            refDCdict[(f, b)] = refDCset[f, b]
            for d in model.rd_set:
                aggDCdict[(f, b, d)] = aggDCset[f, b, d]

    model.refDC = pyo.Param(model.feature_set * model.bin_set, initialize=refDCdict)
    model.aggDC = pyo.Param(model.feature_set * model.bin_set * model.rd_set, initialize=aggDCdict)

    # Decision variables: the mapping matrix and the RD weights for LinearCombination method
    if map == 'OneToOne':
        model.mappedRD = pyo.Var(model.od_set * model.rd_set, domain=pyo.Binary, bounds=(0, 1))
    elif map == 'LinearCombination':
        model.mappedRD = pyo.Var(model.od_set * model.rd_set, domain=pyo.NonNegativeReals, bounds=(0, 1))
    else:
        raise ValueError('The mapping method is not supported')

    model.RD_weight = pyo.Var(model.rd_set, domain=pyo.NonNegativeReals, bounds=(0, ds.shape[0]))

    # Constraints: the total weights of the representative days equal to the original number of days
    def rule_totalWeight(model):
        return sum(model.RD_weight[rd] for rd in model.rd_set) == len(model.od_set)

    model.totalWeight = pyo.Constraint(rule=rule_totalWeight)

    # Constraints: for each original day, the total weights of the representative days equal to 1
    def rule_totalWeightOD(model, od):
        return sum(model.mappedRD[od, rd] for rd in model.rd_set) == 1

    model.totalWeightOD = pyo.Constraint(model.od_set, rule=rule_totalWeightOD)

    # Constraints: the total contribution weight of any representative day equal to the summation of the weights
    # contributing to each representative day
    def rule_totalWeightRD(model, rd):
        return sum(model.mappedRD[od, rd] for od in model.od_set) == model.RD_weight[rd]

    model.totalWeightRD = pyo.Constraint(model.rd_set, rule=rule_totalWeightRD)

    # Declare objective: minimize the error of duration curve and the time-series data
    def rule_totError(model):
        # averaged duration curve error throughout the whole time span for wind and load profiles
        dcError = 1 / (len(model.feature_set) * len(model.bin_set)) * \
                  sum(sum((sum(model.aggDC[f, b, d] * model.RD_weight[d] for d in model.rd_set) / len(model.od_set) -
                           model.refDC[f, b]) ** 2 for b in model.bin_set) for f in model.feature_set)
        # time-series data error throughout the whole time span for wind and load profiles
        tsError = 1 / (len(model.od_set) * len(model.feature_set) * len(model.rtp_max_set)) * \
                  sum(sum(sum((sum(model.rd_feature[rd, f, t] * model.mappedRD[od, rd] for rd in model.rd_set) -
                               model.od_feature[od, f, t]) ** 2 for f in model.feature_set) for t in model.rtp_max_set)
                      for od in model.od_set)

        return dcError + tsError

    model.totError = pyo.Objective(rule=rule_totError, sense=pyo.minimize)

    # timer for building up the mapping optimization problem
    time_build = time.time()

    # Solve the optimization problem
    results = pyo.SolverFactory('gurobi').solve(model, tee=False)

    # Extract the results
    mappedRD_result = model.mappedRD.get_values()
    mappedRD = np.zeros((ds.shape[0], centroids.shape[0]))
    for i in range(ds.shape[0]):
        for j in range(centroids.shape[0]):
            mappedRD[i, j] = mappedRD_result[i, j]

    # Calculate the mismatch between the original day-based time set and the representative days based set
    rdWeightResult = model.RD_weight.get_values()
    tsErrorResult, dcErrorResult = mismatchCompute(ds, centroids, mappedRD, refDCset, aggDCset, rdWeightResult)

    # timer for solving the mapping optimization problem
    time_solve = time.time()

    # print the time for building up and solving the mapping optimization problem
    if timer:
        print(f'The time for building up the mapping optimization problem is {time_build - start_time} seconds')
        print(f'The time for solving the mapping optimization problem is {time_solve - time_build} seconds')

    mappedRD = pd.DataFrame(data=mappedRD)
    return mappedRD, tsErrorResult, dcErrorResult


def mismatchCompute(ds, centroids, mappedRD_numpyMatrix, refDCset, aggDCset, rdWeightResult):
    """
    This function is used to compute the mismatch between the original day-based time set and the representative days
    based set, including the duration curve and the time-series data
    :param ds: the original day-based time set --- Numpy Array (day, feature, time)
    :param centroids: the centroids of the representative days --- Numpy Array (RD_index, feature, time)
    :param mappedRD_numpyMatrix: the mapped matrix of representative days --- Numpy Array (OD_index, RD_index)
    :param refDCset: the reference duration curve based on bins --- Numpy Array (feature, binSize)
    :param aggDCset: the distribution of time points (in percentage) in each bin
                        --- Numpy Array (feature, binSize, RD_index)
    :param rdWeightResult: the weights of all representative days --- 1-D Numpy Array (RD_index)
    :return: None
    """
    dcErrorResult = dc.calDCerror(aggDCset, rdWeightResult, refDCset)
    print(f'The error of the duration curve estimation is {dcErrorResult}')
    tsErrorResult = 1 / (ds.shape[0] * ds.shape[1] * ds.shape[2]) * \
                    sum(sum(sum(((sum(
                        mappedRD_numpyMatrix[od, rd] * centroids[rd, f, t] for rd in range(centroids.shape[0]))) - ds[
                                     od, f, t]) ** 2 for t in range(ds.shape[2])) for f in range(ds.shape[1])) for od in
                        range(ds.shape[0]))
    print(f'The error of the time-series data estimation is {tsErrorResult}')

    return tsErrorResult, dcErrorResult
