import pyomo.environ as pyo
import matplotlib.pyplot as plt
import math
import numpy as np
import pandas as pd
import sysPlanRD.timeSelection.toolbox as toolbox
import sysPlanRD.timeMap.timeMap as timeMap


def totCost(model):
    """
    This function is used to calculate the total cost of the TEP model.
    :param model: the TEP model built up by the function TEP and solved by Pyomo supported solvers
    :return: CostTot: the total cost of the TEP model --- float
    """
    # Total cost
    CostTot = pyo.value(model.cost)
    print('Total cost: ', '%0.2f' % CostTot)
    return CostTot


def investDecision(model):
    """
    This function is used to calculate the investment decision of the TEP model and corresponding investment cost.
    :param model: the TEP model built up by the function TEP and solved by Pyomo supported solvers
    :return: line_construction_dict: the transmission lines to be constructed
                --- dictionary with format {(a, b, i): True}
             wind_construction_dict: the wind farms to be constructed --- dictionary with format {(b, w): capacity}
             IC: the investment cost --- float
    """
    # Investment Decision
    # Transmission line construction
    line_construction = model.indicator_line.get_values()
    line_construction_dict = dict()
    for (a, b, i) in model.line_new_set:
        if line_construction[a, b, i] == 1:
            line_construction_dict[(a, b, i)] = True
    print('The transmission lines to be constructed are: ', line_construction_dict)

    # Wind farm construction
    wind_construction = model.construct_capacity_wind.get_values()
    wind_construction_dict = dict()
    for (b, w) in model.BxW_new:
        if wind_construction[b, w] > 0:
            wind_construction_dict[(b, w)] = wind_construction[b, w]
    print('The wind farms to be constructed are: ', wind_construction_dict)

    # Investment cost
    IC = pyo.value(sum(
        model.line_invest_cost[a, b, i] * model.indicator_line[a, b, i] for (a, b, i) in model.line_new_set) + sum(
        model.BxW_invest_cost[b, w] * model.construct_capacity_wind[b, w] for (b, w) in model.BxW_new))
    print('Investment cost: ', '%0.2f' % IC)

    return line_construction_dict, wind_construction_dict, IC


def operationalCost(model):
    """
    This function is used to calculate the total operational cost and a list of operational cost for individual days
    :param model: the TEP model built up by the function TEP and solved by Pyomo supported solvers
    :return: OC: the total operational cost --- float
             OC_list: a list of operational cost for individual days with no weights involved
              --- list with format [OC_1, OC_2, ...]
    """
    # Total operation cost
    OC = pyo.value(sum(sum(
        sum(model.BxG_cost_1[b, g, d, t] + model.BxG_cost_2[b, g, d, t] for (b, g) in model.BxG) + sum(
            model.VOLL[b, l] * 0.5 * (model.load_shedding[b, l, d, t] + model.load_shedding[b, l, d, t + 1]) *
            model.rtp_duration[d, t] for (b, l) in model.BxL) for t in range(model.rtp_per_day[d] - 1)) *
                       model.rd_weight[d]
                       for d in model.rd_set))
    print('Operation cost: ', '%0.2f' % OC)

    # Operational cost for individual days
    OC_list = []
    for d in model.rd_set:
        OC_list.append(pyo.value(sum(
            sum(model.BxG_cost_1[b, g, d, t] + model.BxG_cost_2[b, g, d, t] for (b, g) in model.BxG) + sum(
                model.VOLL[b, l] * 0.5 * (model.load_shedding[b, l, d, t] + model.load_shedding[b, l, d, t + 1]) *
                model.rtp_duration[d, t] for (b, l) in model.BxL) for t in range(model.rtp_per_day[d] - 1))))

    return OC, OC_list


def compareOC(OC_list_RD, OC_list_original, mapped_label, figure=True, mode='estimation', plot_name='None'):
    """
    This function is used to compare the accurate operation cost for each original day and RD-estimated operation cost
    for each original day.
    :param OC_list_RD: the list of operational cost for each RDs with no weights involved --- list
    :param OC_list_original: the list of accurate operational cost for each original days --- list
    :param mapped_label: the mapping matrix between original days and RDs
            --- Pandas dataframe with format (OD_index, RD_index)
    :param figure: whether to visualize the difference between the original and RD-based operation cost --- boolean
    :param mode: the mode of the operation cost comparison, two options are available: 'estimation' and 'optimal'
    :return:
            diff_OC_relative_OD: the relative difference between the original and RD-estimated operation cost
             for each original day --- list
            diff_OC_real_OD: the difference between the original and RD-estimated operation cost for each original day
            --- list
            diff_OC_relative_RD: the relative difference between the original and RD-estimated operation cost
             for each RD --- list
            diff_OC_real_RD: the difference between the original and RD-estimated operation cost for each RD --- list
    """
    # transform the mapped_label to a numpy matrix
    mapped_label = mapped_label.values  # Numpy Array with format (OD_index, RD_index)

    diff_OC_relative_OD = []
    diff_OC_real_OD = []
    diff_OC_relative_RD = []
    diff_OC_real_RD = []

    rd_weight = toolbox.weightCalculate(mapped_label, method='matrix')

    for i in range(len(OC_list_original)):
        OC_RDtoOD = sum(mapped_label[i, j] * OC_list_RD[j] for j in range(len(OC_list_RD)))
        diff_OC_relative_OD.append((OC_RDtoOD - OC_list_original[i]) / OC_list_original[i])
        diff_OC_real_OD.append(OC_RDtoOD - OC_list_original[i])

    for j in range(len(OC_list_RD)):
        OC_ODtoRD = sum(mapped_label[i, j] * OC_list_original[i] for i in range(len(OC_list_original)))
        diff_OC_real_RD.append(OC_list_RD[j] * rd_weight[j] - OC_ODtoRD)
        OC_ODtoRD_relative = OC_ODtoRD / rd_weight[j]
        diff_OC_relative_RD.append((OC_list_RD[j] - OC_ODtoRD_relative) / OC_ODtoRD_relative)

    if figure:
        # Visualize the mismatch RDtoOD
        # Individual plot
        time_index_original = np.arange(len(OC_list_original), dtype=int)

        # plt.plot(time_index_original, diff_OC_relative_OD, 'b')
        # plt.xlabel('Original day index $(od \in \mathcal{O})$')
        # plt.ylabel('Relative daily operational cost mismatch for each OD')
        # plt.show()

        plt.plot(time_index_original, diff_OC_real_OD, 'b')
        plt.xlabel('Original day index $(od \in \mathcal{O})$')
        if mode == 'estimation':
            plt.ylabel('$\Delta OC[\hat{ID}]$ in terms of each original day [$\$$]')
        elif mode == 'optimal':
            plt.ylabel('$\Delta OC[ID^*]$ in terms of each original day [$\$$]')
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(f'OC_OD_{mode}_{plot_name}.pdf')

        plt.show()

        # # Combined plot
        # # Create figure and first y-axis (left)
        # fig, ax1 = plt.subplots()
        # time_index_original = np.arange(len(OC_list_original), dtype=int)
        # # Plot the first set of data as a line
        # ax1.plot(time_index_original, diff_OC_real_OD, color='b')
        # ax1.set_xlabel('Original day index (OD)')
        # ax1.set_ylabel('Actual operational cost mismatch for each OD (dollar)', color='b')
        # ax1.tick_params('y', colors='b')
        #
        # # Create a twin Axes sharing the x-axis for the second y-axis (right)
        # ax2 = ax1.twinx()
        #
        # # Plot the second set of data as a line
        # ax2.plot(time_index_original, diff_OC_relative_OD, color='r')
        # ax2.set_ylabel('Relative operational cost mismatch for each OD', color='r')
        # ax2.tick_params('y', colors='r')
        #
        # # Set the y-axis range for the two plots so that the 0 line is in the middle
        # rangeSet_1 = max(abs(diff_OC_real_OD[i]) for i in range(len(diff_OC_real_OD)))
        # rangeSet_2 = max(abs(diff_OC_relative_OD[i]) for i in range(len(diff_OC_relative_OD)))
        #
        # ax1.set_ylim(-rangeSet_1, rangeSet_1)
        # ax2.set_ylim(-rangeSet_2, rangeSet_2)
        #
        # plt.show()

        # Visualize the mismatch ODtoRD
        # Individual plot
        # time_index_RD = np.arange(len(diff_OC_relative_RD), dtype=int)
        # plt.bar(time_index_RD, diff_OC_relative_RD)
        # plt.xticks(time_index_RD, rotation='vertical')
        # plt.xlabel('Representative day index (RD)')
        # plt.ylabel('Relative RD operational cost mismatch')
        # plt.show()

        time_index_RD = np.arange(len(diff_OC_real_RD), dtype=int)
        plt.bar(time_index_RD, diff_OC_real_RD)
        plt.xticks(np.arange(0, len(diff_OC_real_RD), step=2, dtype=int), rotation='vertical')
        plt.xlabel('Representative day index $(rd \in \mathcal{R})$')

        if mode == 'estimation':
            plt.ylabel('$\Delta OC[\hat{ID}]$ in terms of each representative day [$\$$]')
        elif mode == 'optimal':
            plt.ylabel('$\Delta OC[ID^*]$ in terms of each representative day [$\$$]')

        plt.tight_layout()

        plt.savefig(f'OC_RD_{mode}_{plot_name}.pdf')

        plt.show()
    else:
        pass

    return diff_OC_relative_OD, diff_OC_real_OD, diff_OC_relative_RD, diff_OC_real_RD


def drawOC_RD(diff_OC_list, cluster, mapped_label):
    """
    Draw the difference between the original and RD-based operation cost for a specific RD cluster. This function is
     only available when one-to-one mapping is used!!!
    :param diff_OC_list: the difference between the original and RD-estimated operation cost for each original day
            --- list
    :param cluster: the cluster index that is of interest
    :param mapped_label: the mapping matrix between original days and RDs
            --- Pandas dataframe with format (OD_index, RD_index)
    :return: None
    """
    # todo: check whether the elements in mapped_label are integers, if not, raise an error
    # Transform the mapped_label into OneToOne Numpy Array format
    mapped_label_array = timeMap.arrayMap(mapped_label)
    # Find out the original day indices that are mapped to the specific cluster
    cluster_index = np.where(mapped_label_array == cluster)[0]
    diff_OC_RD = [diff_OC_list[i] for i in cluster_index]
    # Visualize the difference
    plt.bar(np.arange(len(diff_OC_RD)), diff_OC_RD)
    plt.xticks(np.arange(len(diff_OC_RD)), cluster_index, rotation='vertical')
    plt.tight_layout()
    plt.show()
    return


def drawOC_combined(diff_OC_real_RD_original, diff_OC_real_RD_optimal, plot_name='None'):
    # Combined plot
    # Create figure and first y-axis (left)
    # size of the figure should be long and narrow
    plt.figure(figsize=(18, 6))  # Adjust the size as needed
    fig, ax1 = plt.subplots()
    # Plot the first set of data as bars
    time_index_RD = np.arange(len(diff_OC_real_RD_original), dtype=int)
    width = 0.35  # width of the bars
    ax1.bar(time_index_RD + 1 - width / 2, diff_OC_real_RD_original, width, color='b', alpha=0.7)
    plt.xlabel('Representative day index $(rd \in \hat{Z})$')
    plt.ylabel('$\Delta C^{op}(\hat{x})$ for each RD [$\$$]', color='b')
    ax1.tick_params('y', colors='b')

    # Create a twin Axes sharing the x-axis for the second y-axis (right)
    ax2 = ax1.twinx()

    # Plot the second set of data as bars
    ax2.bar(time_index_RD + 1 + width / 2, diff_OC_real_RD_optimal, width, color='r', alpha=0.7)
    plt.xlabel('Representative day index $(rd \in \hat{Z})$')
    plt.ylabel('$\Delta C^{op}(x^*)$ for each RD [$\$$]', color='r')
    ax2.tick_params('y', colors='r')

    # Set the y-axis range for the two plots so that the 0 line is in the middle
    rangeSet_1 = max(abs(diff_OC_real_RD_original[i]) for i in range(len(diff_OC_real_RD_original)))
    rangeSet_2 = max(abs(diff_OC_real_RD_optimal[i]) for i in range(len(diff_OC_real_RD_optimal)))

    rangeSet_max = max(rangeSet_1, rangeSet_2)

    ax1.set_ylim(-rangeSet_max, rangeSet_max)
    ax2.set_ylim(-rangeSet_max, rangeSet_max)

    plt.xticks(np.arange(0, len(diff_OC_real_RD_original), step=5, dtype=int), rotation='vertical')
    plt.tight_layout()

    plt.savefig(f'OC_RD_combined_{plot_name}.pdf')
    plt.show()

    return


def extremeDaySelection(diff_OC_list, n_extreme, method='weight'):
    """
    This function is used to select the extreme days based on the difference between the original and RD-based
    operation cost. The top 'n_extreme' number of days with the largest absolute difference will be selected.
    :param diff_OC_list: the difference between the original and RD-based operation cost for each original day --- list
    :param n_extreme: the number of extreme days to be selected
    :param method: two options are available: 'weight' and 'equal'.
                    'weight' is used for the weighted selection, 'equal' is used for the equal selection
    :return: extremeDays: the index of extreme days based on the original day index
            --- pandas dataframe with format {'index', 'weight'}
    """
    # Get the absolute value of the difference
    diff_OC_list = [abs(i) for i in diff_OC_list]

    # Get indices and values of the largest n elements
    largest_elements = sorted(enumerate(diff_OC_list), key=lambda x: x[1], reverse=True)[:n_extreme]

    # Unpack the result into separate lists of original day index and weights
    index, weight = zip(*largest_elements)
    index_list = list(index)
    weight_list = list(weight)

    # When the method is 'equal', the weight of each extreme day is set to 1 (equal weight)
    if method == 'equal':
        for i in range(len(weight_list)):
            weight_list[i] = 1

    extremeDays = {'index': index_list, 'weight': weight_list}
    extremeDays = pd.DataFrame(extremeDays)

    return extremeDays


def naturalExtremeDaySelection(ds, n_extreme):
    """
    This function is used to select the extreme days when the biggest net load (load - wind) occurs
    :param ds: day-based data set with format (day, [load, wind], time)
    :param n_extreme: the number of extreme days to be selected
    :return: extremeDays: the index of extreme days based on the original day index
            --- pandas dataframe with format {'index', 'weight'}
    """
    max_net_load = []
    for d in range(ds.shape[0]):
        local_net_load = [ds[d, 0, t] - ds[d, 1, t] for t in range(ds.shape[2])]
        max_net_load.append(np.max(local_net_load))

    # get the index of the top n_extreme days
    extremeDays_list = np.argsort(max_net_load)[-n_extreme:]

    weight_list = [1] * len(extremeDays_list)

    extremeDays = {'index': extremeDays_list, 'weight': weight_list}
    extremeDays = pd.DataFrame(extremeDays)

    return extremeDays


def worstClusterSelection(diff_OC_real_RD):
    """
    This function is used to select the worst performed cluster based on the difference between
    the original set and RD-based set of operation cost for each RD. Only available when one-to-one mapping is used!!!
    :param diff_OC_real_RD:
    :return: worstCluster: the index of the worst performed cluster --- integer
    """
    diff_OC_real_RD_abs = [abs(i) for i in diff_OC_real_RD]
    worstCluster = np.argmax(diff_OC_real_RD_abs)

    return worstCluster


def maxBusAngleDiff(model):
    """
    This function is used to calculate the maximum bus angle difference of the TEP model.
    :param model: the TEP model built up by the function TEP and solved by Pyomo supported solvers
    :return: max_bus_angle_diff: the maximum bus angle difference --- float
    """
    # Maximum bus angle difference
    flow = model.line_loading.get_values()
    bus_angle_diff = dict()
    for (a, b, i, d, t) in flow.keys():
        bus_angle_diff[(a, b, i, d, t)] = abs(
            flow[a, b, i, d, t] / model.base_power / model.line_B[a, b, i] * 360 / (2 * math.pi))

    max_bus_angle_diff = max(bus_angle_diff.values())
    maxkey = max(bus_angle_diff, key=lambda y: abs(bus_angle_diff[y]))
    print('The maximum bus angle difference is between bus', maxkey, ': ', '%.2f' % max_bus_angle_diff, 'degree')

    return max_bus_angle_diff
