import numpy as np
import pandas as pd
import sysPlanRD.timeSelection.toolbox as toolbox
import sysPlanRD.timeMap.timeMap as timeMap
import sysPlanRD.timeSelection.durationCurve as dc
import time
import pyomo.environ as pyo


def optSelect(ds, NRD, bin=10, extremeDays=None, map='OneToOne', timer=True):
    """
    This function is used to select the representative days using optimization method based on two cost functions:
    1. the total error of the duration curve estimation
    2. the sum error of the time-series data
    :param ds: the day-based time set --- Numpy Array with format (day, feature, time)
    :param NRD: the number of representative days --- int
    :param bin: the number of bins for the duration curve estimation --- int
    :param extremeDays: input of extreme days, if None, no extreme days are considered.
                        Extreme days are preserved in the optimization process.
                        --- pandas dataframe with the index - {'index', 'weight'}
    :param map: the mapping method, 'OneToOne' or 'LinearCombination' --- string
    :param timer: the timer for the optimization process --- Boolean
    :returns RD: representative days information --- Pandas Dataframe ['RD_index', 'RD_weights', 'RTP_per_day']
            centroids: centroids of each cluster --- Numpy Array (rd_index, feature, time)
            mappedRD: the mapped time set between the original days and the representative days
                        --- pandas dataframe with format (od_index, rd_index)
    """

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

    # Model parameter building up: wind and load profiles
    # Index Set: originial day index and representative day index
    model.od_set = pyo.RangeSet(0, ds.shape[0] - 1)
    model.feature_set = pyo.RangeSet(0, ds.shape[1] - 1)
    # todo: the varying RTP per day is not supported, all 24 hours are considered
    model.rtp_max_set = pyo.RangeSet(0, ds.shape[2] - 1)
    # Parameter: the features for the original and representative days
    model.od_feature = pyo.Param(model.od_set * model.feature_set * model.rtp_max_set, initialize=ds_dict)

    # Define the reference duration curve and the duration curve matrix
    model.bin_set = pyo.RangeSet(0, bin - 1)

    refDCset = dc.calRefDC(ds, binSize=bin)  # (feature, binSize)
    refDCdict = dict()
    for f in model.feature_set:
        for b in model.bin_set:
            refDCdict[(f, b)] = refDCset[f, b]

    model.refDC = pyo.Param(model.feature_set * model.bin_set, initialize=refDCdict)

    # Decision variables: the mapping matrix and the RD weights
    if map == 'OneToOne':
        model.mappedRD = pyo.Var(model.od_set * model.od_set, domain=pyo.Binary)
    elif map == 'LinearCombination':
        model.mappedRD = pyo.Var(model.od_set * model.od_set, domain=pyo.NonNegativeReals, bounds=(0, 1))
    else:
        raise ValueError('The input map method is not supported.')

    model.RD_weight = pyo.Var(model.od_set, domain=pyo.NonNegativeReals, bounds=(0, ds.shape[0]))
    model.RD_selection = pyo.Var(model.od_set, domain=pyo.Binary)

    # Constraints: the total number of selected representative days equals to NRD
    def rule_totalSelection(model):
        return sum(model.RD_selection[d] for d in model.od_set) == NRD

    model.totalSelection = pyo.Constraint(rule=rule_totalSelection)

    # Constraints: the total weights of the representative days equal to the original number of days
    def rule_totalWeight(model):
        return sum(model.RD_weight[d] for d in model.od_set) == len(model.od_set)

    model.totalWeight = pyo.Constraint(rule=rule_totalWeight)

    # Constraints: for each original day, the total weights of the representative days equal to 1
    def rule_totalWeightOD(model, i):
        return sum(model.mappedRD[i, j] for j in model.od_set) == 1

    model.totalWeightOD = pyo.Constraint(model.od_set, rule=rule_totalWeightOD)

    # Constraints: the total contribution weight of any representative day equal to the summation of the weights
    # contributing to each representative day
    def rule_totalWeightRD(model, j):
        return sum(model.mappedRD[i, j] for i in model.od_set) == model.RD_weight[j]

    model.totalWeightRD = pyo.Constraint(model.od_set, rule=rule_totalWeightRD)

    if extremeDays is not None:
        # Constraints: the extreme days are preserved in the optimization process
        model.ed_set = pyo.RangeSet(0, extremeDays.shape[0] - 1)
        edIndexDict = dict()
        for ed in model.ed_set:
            edIndexDict[ed] = int(extremeDays['index'][ed])
        model.edIndex = pyo.Param(model.ed_set, initialize=edIndexDict)

        def rule_extremeDaysPreserve(model, ed):
            return model.RD_selection[model.edIndex[ed]] == 1

        model.extremeDaysPreserve = pyo.Constraint(model.ed_set, rule=rule_extremeDaysPreserve)

    # Constraints: when day j is not selected, its mapping matrix element is zero so that its contribution to
    # other days are forced to be zero
    def rule_rdMapConservation(model, i, j):
        return model.mappedRD[i, j] <= model.RD_selection[j]

    model.rdMapConservation = pyo.Constraint(model.od_set, model.od_set, rule=rule_rdMapConservation)

    # Constraints: when day i is not selected, its weight is forced to be zero
    def rule_rdWeightConservation(model, i):
        return model.RD_weight[i] <= len(model.od_set) * model.RD_selection[i]

    model.rdWeightConservation = pyo.Constraint(model.od_set, rule=rule_rdWeightConservation)

    # Declare objective: minimize the error of duration curve and the time-series data
    def rule_totError(model):
        # duration curve error throughout the whole time span for wind and load profiles
        dcError = 1 / len(model.feature_set) * 1 / len(model.bin_set) * sum(sum((sum(
            sum(model.od_feature[d, f, t] >= b / len(model.bin_set) for t in range(len(model.rtp_max_set) - 1)) / (
                        len(model.rtp_max_set) - 1) * model.RD_weight[d] for d in model.od_set) / len(model.od_set) -
                                                    model.refDC[f, b]) ** 2 for b in model.bin_set) for f in
                                               model.feature_set)

        # time-series data error throughout the whole time span for wind and load profiles
        tsError = sum(sum(sum(
            sum((model.od_feature[i, f, t] - model.od_feature[j, f, t]) ** 2 for f in model.feature_set) for t in
            model.rtp_max_set) * model.mappedRD[i, j] for j in model.od_set) for i in model.od_set)

        return dcError + tsError
# fixme: remove the following code for LinearCombination method, since it is too computationally expensive.
# fixme: OneToOne is used for RD selection and LinearCombination and OneToOne can be used for time mapping
#     def rule_totError(model):
#         # duration curve error throughout the whole time span for wind and load profiles
#         # dcError = 1 / len(model.bin_set) * sum(sum((sum(
#         #     sum(model.od_feature[d, f, t] >= b / len(model.bin_set) for t in range(len(model.rtp_max_set) - 1)) / (
#         #             len(model.rtp_max_set) - 1) * model.RD_weight[d] for d in model.od_set) / len(model.od_set) -
#         #                                             model.refDC[f, b]) ** 2 for b in model.bin_set) for f in
#         #                                        model.feature_set)
#         dcError = 0
#         # time-series data error throughout the whole time span for wind and load profiles
#         tsError = sum(sum(sum((sum(model.od_feature[j, f, t] * model.mappedRD[i, j] for j in model.od_set) -
#                                model.od_feature[i, f, t]) ** 2 for f in model.feature_set) for t in
#                           model.rtp_max_set)
#                       for i in model.od_set)
#         return dcError + tsError

    model.totError = pyo.Objective(rule=rule_totError, sense=pyo.minimize)

    # timer for building up the mapping optimzation problem
    time_build = time.time()

    # Solve the optimization problem
    results = pyo.SolverFactory('gurobi').solve(model, tee=False)

    # Extract the results
    # find out the selected representative days
    RD_selection_result = model.RD_selection.get_values()
    RD_index = [i for i in range(len(RD_selection_result)) if RD_selection_result[i] > 0.99]

    # generate the centroids / representative days data points set
    centroids = np.zeros((NRD, ds.shape[1], ds.shape[2]))
    for i in range(len(RD_index)):
        centroids[i, :, :] = ds[RD_index[i], :, :]

    if map == 'OneToOne':
        # formulate the RD set
        weights = model.RD_weight.get_values()
        weights = np.array([weights[i] for i in RD_index])

        RD = toolbox.weightOutput(weights, NRD)

        # formulate the mapping matrix
        mappedRD_result = model.mappedRD.get_values()
        mappedRD = np.zeros((ds.shape[0], NRD))
        for od in range(ds.shape[0]):
            for rd in range(NRD):
                mappedRD[od, rd] = mappedRD_result[od, RD_index[rd]]

        aggDCset = dc.dcEstimate(centroids, binSize=bin)  # (feature, binSize, RD_index)
        tsErrorResult, dcErrorResult = timeMap.mismatchCompute(ds, centroids, mappedRD, refDCset, aggDCset, weights)

        mappedRD = pd.DataFrame(data=mappedRD)

    elif map == 'LinearCombination':
        mappedRD, tsErrorResult, dcErrorResult = timeMap.optTimeMap(ds, centroids, map='LinearCombination')
        # for LinearCombination method, the RDs are generated in the mapping process
        weights = toolbox.weightCalculate(mappedRD.values, method='matrix')  # mappedRD is converted to Numpy Array
        RD = toolbox.weightOutput(weights, NRD)
    else:   # map method is not supported
        raise ValueError('The input map method is not supported.')

    # timer for solving the mapping optimization problem
    time_solve = time.time()

    # print the time for building up and solving the mapping optimization problem
    if timer:
        print(f'The time for building up the selection optimization problem is {time_build - start_time} seconds')
        print(f'The time for solving the selection optimization problem is {time_solve - time_build} seconds')

    return RD, centroids, mappedRD, tsErrorResult, dcErrorResult
