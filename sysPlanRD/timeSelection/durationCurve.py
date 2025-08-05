# imports
import numpy as np
import sysPlanRD.timeSelection.toolbox as toolbox
import matplotlib.pyplot as plt


def dcEstimate(ds_day, binSize=10):
    """
    Estimate the duration curve for each input day based on the reference duration curve threshold bins
    :param ds_day: day-based time set --- Numpy Array with format (day, feature, time)
    :param binSize: number of bins --- int
    :return: durationCurveMatrix: the distribution of time points (in percentage) in each bin
            --- Numpy Array with format (feature, binSize, RD_index)
    """
    # calculate the duration curve for each day based on the reference duration curve threshold
    durationCurveMatrix = np.zeros((ds_day.shape[1], binSize, ds_day.shape[0]))
    for f in range(ds_day.shape[1]):
        for b in range(binSize):
            for d in range(ds_day.shape[0]):
                # the last time point is not considered because it is the end of the day with duration of 0
                durationCurveMatrix[f, b, d] = sum(ds_day[d, f, :-1] >= b / binSize) / (ds_day.shape[2] - 1)
    return durationCurveMatrix


def calRefDC(ds_day, binSize=10):
    """
    Calculate the reference duration curve based on the number of bins
    :param ds_day: day-based time set --- Numpy Array with format (day, feature, time)
    :param binSize: number of bins --- int
    :return: refDC: reference duration curve --- Numpy Array with format (feature, binSize)
    """
    # calculate the reference duration curve threshold for each feature
    refDC = np.zeros((ds_day.shape[1], binSize))
    for f in range(ds_day.shape[1]):
        for d in range(ds_day.shape[0]):
            for b in range(binSize):
                # the last time point is not considered because it is the end of the day with duration of 0
                refDC[f, b] += (ds_day[d, f, :-1] >= b / binSize).sum() / (ds_day.shape[0] * (ds_day.shape[2] - 1))
    return refDC


def calDCerror(aggDC, rd_weight, refDC):
    """
    Calculate the error of the duration curve estimation based on the bin-threshold reference duration curve.
    Multiple features are considered as sum of the errors of each feature.
    :param aggDC: the distribution of time points (in percentage) in each bin
                    --- Numpy Array with format (feature, binSize, RD_index)
    :param rd_weight: the weights of all representative days --- 1-D Numpy Array with index (RD_index)
    :param refDC: the reference duration curve based on bins --- Numpy Array with format (feature, binSize)
    :return: dcError: the normalized error of the duration curve estimation range from 0 to 1 --- float
    """
    dcError = 1 / (refDC.shape[0] * refDC.shape[1]) * \
              sum(sum((sum(aggDC[f, b, d] * rd_weight[d] for d in range(aggDC.shape[2])) / sum(
                  rd_weight[d] for d in range(aggDC.shape[2])) - refDC[f, b]) ** 2 for b in range(refDC.shape[1]))
                  for f in range(refDC.shape[0]))
    return dcError


def calDCerror_file(originalTimeFile, estimatedTimeFile, binSize=10):
    """
    Calculate the error of the duration curve estimation based on the bin-threshold reference duration curve
    :param originalTimeFile: the original time set file
    :param estimatedTimeFile: the estimated time set file
    :param binSize: the number of bins --- int
    :return: dcError: the error of the duration curve estimation --- float
    """
    ds_day, OD_info = toolbox.loadDataSet(originalTimeFile)
    rd_day, RD_info = toolbox.loadDataSet(estimatedTimeFile)
    aggDC = dcEstimate(rd_day, binSize)
    rd_weight = RD_info['RD_weights'].values
    refDC = calRefDC(ds_day, binSize)
    dcError = calDCerror(aggDC, rd_weight, refDC)
    return dcError


def drawDCmap(ds_day, durationCurveMatrix, featureName, binSize=10):
    """
    Draw the duration curve mapping for each original day based on the input feature: (load, wind)
    :param ds_day: day-based time set --- Numpy Array with format (day, feature, time)
    :param durationCurveMatrix: the distribution of time points in each bin
            --- Numpy array format (feature, binSize, RD_index)
    :param featureName: interested feature, options - 'Load factor' or 'Wind factor'
    :param binSize: the number of bins --- int
    :return: None
    """
    # fixme: for the load factor, the minimum value is 0.44, so the color bar should be yellow until the 4th bin,
    #  which is not the case right now.
    # select the feature for drawing
    if featureName == 'Load factor':
        feature = 0
    elif featureName == 'Wind factor':
        feature = 1
    else:
        raise ValueError('Feature name is not supported')

    grid = durationCurveMatrix[feature, :, :]

    # Create a figure and axis
    fig, ax = plt.subplots()

    # Display the 2-D grid with adjusted aspect ratio
    cax = ax.imshow(grid, cmap='viridis', interpolation='nearest', aspect='auto')

    # Add a colorbar legend
    cbar = plt.colorbar(cax)

    # Customize the plot
    ax.set_title(f'Duration Curve of {featureName} for each original day')

    # Set x-axis ticks for better readability
    xticks = np.linspace(0, ds_day.shape[0] - 1, binSize, dtype=int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(i) for i in xticks])
    ax.set_yticks(np.arange(0, durationCurveMatrix.shape[1]))  # Adjust the y-axis ticks for better readability
    ax.set_xlabel('Days')
    ax.set_ylabel('Bins')
    # Reverse the y-axis
    ax.invert_yaxis()

    plt.show()

    return


def drawDC(featureName, *timeFiles):
    """
    Draw the duration curve of the whole input time set for the interested feature: (load, wind)
    :param featureName: interested feature, options - 'Load factor' or 'Wind factor'
    :param timeFile: input time set file, format - excel file
    :return: None
    """
    # select the feature for drawing
    if featureName == 'Load factor':
        feature = 0
    elif featureName == 'Wind factor':
        feature = 1
    else:
        raise ValueError('Feature name is not supported')

    # create the canvas for the duration curve
    plt.figure()

    for timeFile in timeFiles:
        # load the day-based time set from the generated time set file
        ds_day, RD_info = toolbox.loadDataSet(timeFile)
        RD_time = np.zeros((ds_day.shape[0] * (ds_day.shape[2] - 1), 2))  # (RD_index, weight)

        # The last time point is not considered because it is the end of the day with duration of 0
        for d in range(ds_day.shape[0]):
            RD_time[d * (ds_day.shape[2] - 1):(d + 1) * (ds_day.shape[2] - 1), 0] = ds_day[d, feature, :-1]
            RD_time[d * (ds_day.shape[2] - 1):(d + 1) * (ds_day.shape[2] - 1), 1] = RD_info['RD_weights'][d]

        # Sort the RD_time based on the RD_index with descending order
        sorted_RD_time = RD_time[np.argsort(RD_time[:, 0])[::-1]]

        # draw the duration curve for load factor for each original day
        percentile_RD = np.zeros(RD_time.shape[0])  # (feature values, percentile)

        # Calculate the total time span
        totTime = np.sum(sorted_RD_time[:, 1])

        for i in range(RD_time.shape[0]):
            percentile_RD[i] = np.sum(sorted_RD_time[:i + 1, 1]) / totTime

        # Plotting the duration curve for a single column
        plt.plot(percentile_RD, sorted_RD_time[:, 0], label=f'{timeFile}')

    plt.title(f'Duration Curve of {featureName}')
    plt.xlabel('Percentile')
    plt.ylabel(f'{featureName} / per unit')
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.show()

    return


if __name__ == '__main__':
    # test the load duration curve estimation
    timeName_original = 'full_time_set'
    timeName_updated = 'RepresentativeSet_hier_extreme'
    ds_day, RD_original = toolbox.loadDataSet(timeName_original)

    # refDC = refDC(ds_day, 10)
    # durationCurveMatrix = duationCurveEstimation(ds_day, refDC)
    #
    # # draw the duration curve for load factor for each original day
    # drawDCmap(ds_day, durationCurveMatrix, 'Load factor', 10)
    #
    # # draw the duration curve for wind factor for each original day
    # drawDCmap(ds_day, durationCurveMatrix, 'Wind factor', 10)

    # draw the duration curve for load factor for the whole time set
    drawDC('Load factor', timeName_original)
    # draw the duration curve for wind factor for the whole time set
