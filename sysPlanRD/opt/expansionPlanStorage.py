# Imports
import pandas as pd
import numpy as np
import math
import pyomo.environ as pyo
import sysPlanRD.timeSelection.toolbox as toolbox
import sysPlanRD.opt.metrics as metrics
import time


def _loadNetwork(network_file):
    """
    This function is used to load the existing and planned network information from the excel file.

    :param network_file: The excel file containing the network information --- string
    :return: net_bus: The bus information
             net_load: The load information
             net_gen: The generator information
             net_line: The transmission line information
             net_poly_cost: The polynomial cost information
             net_ess: The energy storage system information
             plan_wind: The planned wind capacity
             plan_line: The planned transmission lines
             plan_ess: The planned energy storage system
             net_base_power: The base power for per unit calculation
             net_delivery_time: The delivery time used for ramp limit calculation
    """

    # load the existing network
    net_bus = pd.read_excel(f'{network_file}.xlsx', sheet_name='Bus')  # Bus
    net_load = pd.read_excel(f'{network_file}.xlsx', sheet_name='Load')  # Load
    net_gen = pd.read_excel(f'{network_file}.xlsx', sheet_name='Gen')  # thermal generators
    net_line = pd.read_excel(f'{network_file}.xlsx', sheet_name='Line')  # Transmission lines and transformers
    net_poly_cost = pd.read_excel(f'{network_file}.xlsx', sheet_name='PolyCost')  # Polynomial cost of generation
    net_ess = pd.read_excel(f'{network_file}.xlsx', sheet_name='Ess')  # Storage information

    net_base_power = net_bus['base_power_mw'][0]  # base power for per unit calculation (unit: MW)

    # load the planning data
    plan_wind = pd.read_excel(f'{network_file}.xlsx', sheet_name='GenPlan')  # planned wind capacity
    plan_line = pd.read_excel(f'{network_file}.xlsx', sheet_name='LinePlan')  # planned transmission lines
    plan_ess = pd.read_excel(f'{network_file}.xlsx', sheet_name='EssPlan')  # planned energy storage system

    # delivery time used for ramp limit calculation (unit: hour)
    net_delivery_time = net_gen['Delivery time(min)'][0] / 60

    return (net_bus, net_load, net_gen, net_line, net_poly_cost, net_ess,
            plan_wind, plan_line, plan_ess,
            net_base_power, net_delivery_time)


def _loadTimeSet(time_data):
    """
    This function is used to load the time information from the excel file.
    :param time_data: the excel file of the time set --- string
    :return:
    """
    rd_info = pd.read_excel(f'{time_data}.xlsx', sheet_name='RD_info')  # Representative days information
    rtp_info = pd.read_excel(f'{time_data}.xlsx', sheet_name='RTP_info')  # Representative time points information
    mapped_rd = pd.read_excel(f'{time_data}.xlsx', sheet_name='RD_mapping')  # Mapping between RDs and original days

    return rd_info, rtp_info, mapped_rd


def optBuild(network_data, time_data, bptsCnt=10, timer=True):
    """
    This function is used to build the optimization problem for the TEP model from the input time data and network data.

    :param network_data: The excel file containing the network information --- string
    :param time_data: The excel file of the time set --- string
    :param bptsCnt: The number of breakpoints for the convex envelope method used for the quadratic cost
                    function --- int
    :return: model: the Pyomo optimization model for the TEP model
    """
    # set up the timer
    start_time = time.time()

    # load the network data
    (net_bus, net_load, net_gen, net_line, net_poly_cost, net_ess,
     plan_wind, plan_line, plan_ess,
     net_base_power, net_delivery_time) = _loadNetwork(network_data)

    # load the time data
    rd_info, rtp_info, mapped_rd = _loadTimeSet(time_data)

    # Creating optimization problem
    model = pyo.ConcreteModel()

    # ---------- Time series implementation ----------
    # Index Set: Representative day index
    model.rd_set = pyo.RangeSet(0, rd_info['RD_index'][rd_info.shape[0] - 1])
    # Index Set: Original day index
    model.od_set = pyo.RangeSet(0, sum(rd_info['RD_weights'][i] for i in model.rd_set) - 1)

    rd_weight_set = dict()
    rtp_per_day_set = dict()
    for i in model.rd_set:
        rd_weight_set[i] = rd_info['RD_weights'][i]
        rtp_per_day_set[i] = rd_info['RTP_per_day'][i]
    # Parameter: Weights of representative days
    model.rd_weight = pyo.Param(model.rd_set, initialize=rd_weight_set)
    # Parameter: The number of representative time points for each representative day
    model.rtp_per_day = pyo.Param(model.rd_set, initialize=rtp_per_day_set)
    # Index Set: the maximum possible Representative time point index for each representative day
    model.rtp_max_set = pyo.RangeSet(0, max(rd_info['RTP_per_day']) - 1)

    WindFactor_set = dict()
    LoadFactor_set = dict()
    rtp_duration_set = dict()
    for i in range(rtp_info['RD_index'].shape[0]):
        WindFactor_set[(rtp_info['RD_index'][i], rtp_info['RTP_index'][i])] = rtp_info['Wind_factor'][i]
        LoadFactor_set[(rtp_info['RD_index'][i], rtp_info['RTP_index'][i])] = rtp_info['Load_factor'][i]
        if rtp_info['Duration'][i] != 0:
            rtp_duration_set[(rtp_info['RD_index'][i], rtp_info['RTP_index'][i])] = rtp_info['Duration'][i]

    # Index Set: RD and RTP pair (RD_index, RTP_index)
    model.time_point_set = pyo.Set(within=model.rd_set * model.rtp_max_set, initialize=WindFactor_set.keys())
    # Index Set: RD and representative time interval pair (RD_index, RTP_index)
    model.time_interval_set = pyo.Set(within=model.rd_set * model.rtp_max_set, initialize=rtp_duration_set.keys())
    # Parameter: Duration of each representative time point excluding the last RTP of the day,
    #            which is 0:00am of the next day
    model.rtp_duration = pyo.Param(model.time_interval_set, initialize=rtp_duration_set)

    # Parameter: Wind factor and load factor for each time point
    model.WindFactor = pyo.Param(model.time_point_set, initialize=WindFactor_set)
    model.LoadFactor = pyo.Param(model.time_point_set, initialize=LoadFactor_set)

    # Parameter: time mapping between representative days and original days
    mapped_rd_set = dict()
    for i in model.od_set:
        for j in model.rd_set:
            mapped_rd_set[(i, j)] = mapped_rd[j][i]
    model.mapped_rd = pyo.Param(model.od_set * model.rd_set, initialize=mapped_rd_set)

    # ---------- Network information implementation ----------
    # Parameter: Base apparent power for power balance calculation
    model.base_power = pyo.Param(initialize=net_base_power)
    # Parameter: delivery time (tao) for ramp limit calculation
    model.delivery_time = pyo.Param(initialize=net_delivery_time)

    # Index Set: Bus --- starting from 0
    model.bus_set = pyo.RangeSet(0, net_bus.shape[0] - 1)

    # Variable: Individual bus voltage angle at each RTP
    model.bus_angle = pyo.Var(model.bus_set * model.time_point_set,
                              bounds=(-math.pi / 2, math.pi / 2),
                              domain=pyo.Reals)

    # Thermal Generators
    # Index Set: All possible wind farms and thermal generators
    model.gen_set = pyo.RangeSet(0, net_gen.shape[0] + plan_wind.shape[0] - 1)  # contains all possible generators

    BxG_capacity_set = dict()
    BxG_ramp_set = dict()
    BxG_unit_cost_set = dict()
    for i in range(net_gen['bus'].shape[0]):
        if net_gen['type'][i] == 'thermal':
            # Generator capacity set
            BxG_capacity_set[(net_gen['bus'][i], i)] = net_gen['max_p_mw'][i]
            # Generator ramp constraint Set: unit is changed to MW/h
            BxG_ramp_set[(net_gen['bus'][i], i)] = net_gen['RampRate (MW/min)'][i] * 60
            # Generator cost parameter Set
            BxG_unit_cost_set[(net_gen['bus'][i], i)] = [net_poly_cost['cp2_dollar_per_mw2'][i],
                                                         net_poly_cost['cp1_dollar_per_mw'][i],
                                                         net_poly_cost['cp0_dollar'][i]]

    # Index Set: Bus and Thermal Generator pair (bus_index, gen_index)
    model.BxG = pyo.Set(within=model.bus_set * model.gen_set, initialize=BxG_capacity_set.keys())

    # Parameter: Generator capacity for individual thermal generators
    model.BxG_capacity = pyo.Param(model.BxG, initialize=BxG_capacity_set)
    # Parameter: Ramp constraint for individual thermal generators
    model.BxG_ramp_limit = pyo.Param(model.BxG, initialize=BxG_ramp_set)
    # Parameter: Quadratic cost for individual thermal generators
    model.BxG_unit_cost = pyo.Param(model.BxG, initialize=BxG_unit_cost_set, within=pyo.Any)

    # Linear lower convex envelope for non-linear thermal generator cost function
    # generating piecewise breakpoints
    BxG_bpts_set = dict()
    for (b, g) in model.BxG:
        for i in range(bptsCnt):
            BxG_bpts_set[(b, g, i)] = i * net_gen['max_p_mw'][g] / (bptsCnt - 1)

    # Index Set: The number of breakpoints
    model.k_set = pyo.RangeSet(0, bptsCnt - 1)

    # Index Set: Bus, Generator, k, and time interval pair (bus_index, gen_index, k, time_interval)
    model.BxG_bpts_k_rtp_set = pyo.Set(
        within=model.bus_set * model.gen_set * model.k_set * model.time_interval_set,
        initialize=BxG_bpts_set.keys() * model.time_interval_set)  # [bus, gen_index, k, rd, time_interval]

    # Parameter: Cost function values used for linear lower convex envelope
    model.BxG_bpts_k = pyo.Param(model.BxG * model.k_set, initialize=BxG_bpts_set)

    # Variable: Individual thermal generator power output at each RTP
    model.Pg = pyo.Var(model.BxG * model.time_point_set, domain=pyo.NonNegativeReals)
    # Variable: Reserved individual generator capacity for each RTP
    model.P_reserve = pyo.Var(model.BxG * model.time_point_set, domain=pyo.NonNegativeReals)
    # Variable: generation cost for individual generators for each RTP (lower convex envelope method)
    model.BxG_cost_1 = pyo.Var(model.BxG * model.time_interval_set, domain=pyo.NonNegativeReals)
    model.BxG_cost_2 = pyo.Var(model.BxG * model.time_interval_set, domain=pyo.NonNegativeReals)

    # Wind Farms
    BxW_capacity_set = dict()
    BxW_old_set = dict()
    BxW_InvestCost_set = dict()
    for i in range(net_gen['bus'].shape[0]):
        if net_gen['type'][i] == 'wind':
            # Wind farm peak value set
            BxW_capacity_set[(net_gen['bus'][i], i)] = net_gen['max_p_mw'][i]
            # create the index set for existing wind farms
            BxW_old_set[(net_gen['bus'][i], i)] = 1

    for i in range(plan_wind['bus'].shape[0]):
        # Potential wind farm max capacity set
        BxW_capacity_set[(plan_wind['bus'][i], i + net_gen.shape[0])] = plan_wind['max_p_mw'][i]
        # create the investment cost set for planned wind farms, unit: dollar/MW
        BxW_InvestCost_set[(plan_wind['bus'][i], i + net_gen.shape[0])] = plan_wind['InvestCost_wind_dollar_per_mw'][i]

    # Index Set: Bus and existing wind farm pair (bus_index, wind_index)
    model.BxW_old = pyo.Set(within=model.bus_set * model.gen_set, initialize=BxW_old_set.keys())
    # Index Set: Bus and planned wind farm pair (bus_index, wind_index)
    model.BxW_new = pyo.Set(within=model.bus_set * model.gen_set, initialize=BxW_InvestCost_set.keys())
    # Index Set: Bus and existing and planned wind farm pair (bus_index, wind_index)
    model.BxW_combined = pyo.Set(within=model.bus_set * model.gen_set, initialize=BxW_capacity_set.keys())

    # Parameter: peak capacity for all existing and planned wind farms
    model.BxW_capacity = pyo.Param(model.BxW_combined, initialize=BxW_capacity_set)
    # Parameter: investment cost for planned wind farms
    model.BxW_invest_cost = pyo.Param(model.BxW_new, initialize=BxW_InvestCost_set)

    # Variable: Individual wind farm power output at each RTP (existing and planned)
    model.Pw = pyo.Var(model.BxW_combined * model.time_point_set, domain=pyo.NonNegativeReals)
    # Variable: planned capacity for wind farm construction
    model.construct_capacity_wind = pyo.Var(model.BxW_new, domain=pyo.NonNegativeReals)

    # Loads
    # Index Set: Bus and Load pair with time (bus_index, load_index, RD_index, RTP_index)
    model.load_set = pyo.RangeSet(0, net_load.shape[0] - 1)  # contains only existing loads

    BxL_peak_set = dict()
    BxL_VOLL_set = dict()
    for i in range(net_load['bus'].shape[0]):
        # create the set for peak load value for each load
        BxL_peak_set[(net_load['bus'][i], i)] = net_load['p_mw'][i]
        # create the set for VOLL for each load
        BxL_VOLL_set[(net_load['bus'][i], i)] = net_load['VOLL_dollar_per_mwh'][i]

    # Index Set: Bus and peak load pair (bus_index, load_index)
    model.BxL = pyo.Set(within=model.bus_set * model.load_set, initialize=BxL_peak_set.keys())

    # # Parameter: load at each RTP
    # Parameter: the value of peak load for each load
    model.P_load_peak = pyo.Param(model.BxL, initialize=BxL_peak_set)
    # Parameter: VOLL for individual load
    model.VOLL = pyo.Param(model.BxL, initialize=BxL_VOLL_set)
    # Variable: load shedding for individual load for each RTP
    model.load_shedding = pyo.Var(model.BxL * model.time_point_set, domain=pyo.NonNegativeReals)

    # Transmission lines
    # Index Set: Transmission line (from_bus, to_bus, line_index), including existing lines and planned lines
    model.line_index_set = pyo.RangeSet(0, net_line.shape[0] + plan_line.shape[0] - 1)
    # Transmission Line susceptance and maximum loading set for existing lines and planned lines
    line_B_set = dict()
    line_old_index_set = dict()
    line_loading_limit_set = dict()
    # Investment cost for planned lines
    line_InvestCost_set = dict()
    # big M for the line construction indicator constraints
    M_new_line_set = dict()
    # implement the per-unit value of susceptance for each line
    for i in range(net_line['from_bus'].shape[0]):
        line_B_set[(net_line['from_bus'][i], net_line['to_bus'][i], i)] = net_line['B_pu'][i]  # Unit: pu
        line_loading_limit_set[(net_line['from_bus'][i], net_line['to_bus'][i], i)] = net_line['flow_max_mw'][
            i]  # Unit: MW
        # create the index set for existing lines
        line_old_index_set[(net_line['from_bus'][i], net_line['to_bus'][i], i)] = 1

    for i in range(plan_line['from_bus'].shape[0]):
        line_B_set[(plan_line['from_bus'][i], plan_line['to_bus'][i], net_line.shape[0] + i)] = \
            plan_line['B_pu'][i]  # Unit: pu
        line_InvestCost_set[(plan_line['from_bus'][i], plan_line['to_bus'][i], net_line.shape[0] + i)] = \
            plan_line['InvestCost_Mdollar'][i] * 1e6  # Unit: dollar
        line_loading_limit_set[(plan_line['from_bus'][i], plan_line['to_bus'][i], net_line.shape[0] + i)] = \
            plan_line['flow_max_mw'][i]  # Unit: MW
        M_new_line_set[(plan_line['from_bus'][i], plan_line['to_bus'][i], net_line.shape[0] + i)] = \
            net_base_power * math.pi / 2 * line_B_set[
                (plan_line['from_bus'][i], plan_line['to_bus'][i], net_line.shape[0] + i)]

    # Index Set: Transmission line (from_bus, to_bus, line_index)
    model.line_old_set = pyo.Set(within=model.bus_set * model.bus_set * model.line_index_set,
                                 initialize=line_old_index_set.keys())
    model.line_new_set = pyo.Set(within=model.bus_set * model.bus_set * model.line_index_set,
                                 initialize=line_InvestCost_set.keys())
    model.line_combined_set = pyo.Set(within=model.bus_set * model.bus_set * model.line_index_set,
                                      initialize=line_B_set.keys())

    # Parameter: Line loading limitation, including existing and planned lines
    model.line_loading_limit = pyo.Param(model.line_combined_set, initialize=line_loading_limit_set)
    # Parameter: Line susceptance in pu value
    model.line_B = pyo.Param(model.line_combined_set, initialize=line_B_set)
    # Parameter: Investment cost for individual transmission lines
    model.line_invest_cost = pyo.Param(model.line_new_set, initialize=line_InvestCost_set)
    # Parameter: big M for the line construction indicator constraints
    model.M_new_line = pyo.Param(model.line_new_set, initialize=M_new_line_set)

    # Variable: Power transmitted through individual lines for each RTP
    model.line_loading = pyo.Var(model.line_combined_set * model.time_point_set, domain=pyo.Reals)
    # Variable: indicator for transmission line construction
    model.indicator_line = pyo.Var(model.line_new_set, domain=pyo.Binary)

    # ---------- Energy Storage System (Ess) implementation ----------
    BxE_capacity_set = dict()
    BxE_power_energy_ratio_set = dict()
    BxE_eff_c_set = dict()
    BxE_eff_d_set = dict()
    BxE_invest_cost_set = dict()
    BxE_type_set = dict()
    BxE_old_index_set = dict()

    for i in range(net_ess['bus'].shape[0]):
        # ESS capacity set
        BxE_capacity_set[(net_ess['bus'][i], i)] = net_ess['energy_capacity_mwh'][i]
        # ESS power to energy ratio set
        BxE_power_energy_ratio_set[(net_ess['bus'][i], i)] = net_ess['power_to_energy_ratio'][i]
        # ESS charging efficiency set
        BxE_eff_c_set[(net_ess['bus'][i], i)] = net_ess['eff_c'][i]
        # ESS discharging efficiency set
        BxE_eff_d_set[(net_ess['bus'][i], i)] = net_ess['eff_d'][i]
        # ESS type set
        # todo: the type of ESS is hard coded here, need to be improved
        if net_ess['type'][i] == 'day':
            BxE_type_set[(net_ess['bus'][i], i)] = 1
        elif net_ess['type'][i] == 'month':
            BxE_type_set[(net_ess['bus'][i], i)] = 30
        elif net_ess['type'][i] == 'season':
            BxE_type_set[(net_ess['bus'][i], i)] = 90
        elif net_ess['type'][i] == 'year':
            BxE_type_set[(net_ess['bus'][i], i)] = 365
        else:
            raise ValueError('The input ESS type is not supported.')
        # Existing ESS index set
        BxE_old_index_set[(net_ess['bus'][i], i)] = 1

    for i in range(plan_ess['bus'].shape[0]):
        # Potential ESS capacity set
        BxE_capacity_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = plan_ess['energy_capacity_mwh'][i]
        # ESS power to energy ratio set
        BxE_power_energy_ratio_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = plan_ess['power_to_energy_ratio'][i]
        # ESS charging efficiency set
        BxE_eff_c_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = plan_ess['eff_c'][i]
        # ESS discharging efficiency set
        BxE_eff_d_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = plan_ess['eff_d'][i]
        # ESS type set
        # todo: the type of ESS is hard coded here, need to be improved
        if plan_ess['type'][i] == 'day':
            BxE_type_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = 1
        elif plan_ess['type'][i] == 'month':
            BxE_type_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = 30
        elif plan_ess['type'][i] == 'season':
            BxE_type_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = 90
        elif plan_ess['type'][i] == 'year':
            BxE_type_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = 365

        # ESS investment cost set
        BxE_invest_cost_set[(plan_ess['bus'][i], i + net_ess.shape[0])] = \
            plan_ess['InvestCost_ess_dollar_per_mwh'][i]  # Unit: dollar

    # Index Set: Ess (bus_index, ess_index)
    model.ess_set = pyo.RangeSet(0, net_ess.shape[0] + plan_ess.shape[0] - 1)
    model.BxE_combined_set = pyo.Set(within=model.bus_set * model.ess_set, initialize=BxE_capacity_set.keys())
    model.BxE_old_set = pyo.Set(within=model.bus_set * model.ess_set, initialize=BxE_old_index_set.keys())
    model.BxE_new_set = pyo.Set(within=model.bus_set * model.ess_set, initialize=BxE_invest_cost_set.keys())

    # Parameter: ESS capacity for individual ESS, including existing and planned ESS
    model.BxE_capacity = pyo.Param(model.BxE_combined_set, initialize=BxE_capacity_set)
    # Parameter: ESS power to energy ratio for individual ESS, including existing and planned ESS
    model.BxE_power_energy_ratio = pyo.Param(model.BxE_combined_set, initialize=BxE_power_energy_ratio_set)
    # Parameter: ESS charging efficiency for individual ESS, including existing and planned ESS
    model.BxE_eff_c = pyo.Param(model.BxE_combined_set, initialize=BxE_eff_c_set)
    # Parameter: ESS discharging efficiency for individual ESS, including existing and planned ESS
    model.BxE_eff_d = pyo.Param(model.BxE_combined_set, initialize=BxE_eff_d_set)
    # Parameter: ESS investment cost for planned ESS
    model.BxE_invest_cost = pyo.Param(model.BxE_new_set, initialize=BxE_invest_cost_set)
    # Parameter: ESS type for individual ESS, including existing and planned ESS
    model.BxE_type = pyo.Param(model.BxE_combined_set, initialize=BxE_type_set)

    # Variable: ESS charging power for individual ESS for each RTP
    model.Pess_c = pyo.Var(model.BxE_combined_set * model.time_point_set, domain=pyo.NonNegativeReals)
    # Variable: ESS discharging power for individual ESS for each RTP
    model.Pess_d = pyo.Var(model.BxE_combined_set * model.time_point_set, domain=pyo.NonNegativeReals)

    # ---------- Constraints and Objective Function ----------
    # Constraints for the convex envelope of the quadratic generator cost function
    # Generator Cost, calculated by convex envelope method
    # for each generator, for each k and (d,t), the convex envelope applies
    def rule_convex_envelope_1(model, b, g, k, d, t):
        return model.BxG_cost_1[b, g, d, t] / model.rtp_duration[d, t] >= (
                model.BxG_unit_cost[b, g][0] * model.BxG_bpts_k[b, g, k] + model.BxG_unit_cost[b, g][1]) * 0.5 * (
                model.Pg[b, g, d, t] + model.Pg[b, g, d, t + 1]) - 0.5 * model.BxG_unit_cost[b, g][0] * \
            model.BxG_bpts_k[b, g, k] ** 2

    model.convex_envelope_1 = pyo.Constraint(model.BxG_bpts_k_rtp_set, rule=rule_convex_envelope_1)

    def rule_convex_envelope_2(model, b, g, k, d, t):
        return model.BxG_cost_2[b, g, d, t] / model.rtp_duration[d, t] >= model.BxG_unit_cost[b, g][0] * \
            model.BxG_bpts_k[b, g, k] / 12 * (model.Pg[b, g, d, t] - model.Pg[b, g, d, t + 1]) - 1 / 24 * \
            model.BxG_unit_cost[b, g][0] * model.BxG_bpts_k[b, g, k] ** 2

    model.convex_envelope_2 = pyo.Constraint(model.BxG_bpts_k_rtp_set, rule=rule_convex_envelope_2)

    def rule_convex_envelope_3(model, b, g, k, d, t):
        return model.BxG_cost_2[b, g, d, t] / model.rtp_duration[d, t] >= -1 * model.BxG_unit_cost[b, g][0] * \
            model.BxG_bpts_k[b, g, k] / 12 * (model.Pg[b, g, d, t] - model.Pg[b, g, d, t + 1]) - 1 / 24 * \
            model.BxG_unit_cost[b, g][0] * model.BxG_bpts_k[b, g, k] ** 2

    model.convex_envelope_3 = pyo.Constraint(model.BxG_bpts_k_rtp_set, rule=rule_convex_envelope_3)

    # Constraints for loading shedding
    def load_shedding_upper_limit_rule(model, b, l, d, t):
        return model.load_shedding[b, l, d, t] <= 0.5 * model.P_load_peak[b, l] * model.LoadFactor[d, t]

    model.load_shedding_upper_limit = pyo.Constraint(model.BxL * model.time_point_set,
                                                     rule=load_shedding_upper_limit_rule)

    # Power balance for all t
    def power_balance_rule(model, bus, d, t):
        local_gen = sum(model.Pg[b, g, d, t] for (b, g) in model.BxG if b == bus)
        local_P_load = sum(model.P_load_peak[b, l] * model.LoadFactor[d, t] for (b, l) in model.BxL if b == bus)
        local_wind = sum(model.Pw[b, w, d, t] for (b, w) in model.BxW_combined if b == bus)
        local_shedding = sum([model.load_shedding[b, l, d, t] for (b, l) in model.BxL if b == bus])
        inflow_power = sum(model.line_loading[a, b, i, d, t] for (a, b, i) in model.line_combined_set if b == bus) - \
                       sum(model.line_loading[a, b, i, d, t] for (a, b, i) in model.line_combined_set if a == bus)
        local_ess_inflow = sum(
            model.Pess_d[b, e, d, t] - model.Pess_c[b, e, d, t] for (b, e) in model.BxE_combined_set if b == bus)

        return local_P_load == local_gen + local_wind + local_shedding + inflow_power + local_ess_inflow

    model.power_balance = pyo.Constraint(model.bus_set * model.time_point_set, rule=power_balance_rule)

    # Line loading constraints
    def P_line_old_limiting_rule(model, a, b, i, d, t):
        # the absolute value of line loading should be within the limit
        return model.line_loading[a, b, i, d, t] <= model.line_loading_limit[a, b, i]

    model.P_line_old_limit = pyo.Constraint(model.line_old_set * model.time_point_set,
                                            rule=P_line_old_limiting_rule)

    def N_line_old_limiting_rule(model, a, b, i, d, t):
        # the absolute value of line loading should be within the limit for all t
        return model.line_loading[a, b, i, d, t] >= -model.line_loading_limit[a, b, i]

    model.N_line_old_limit = pyo.Constraint(model.line_old_set * model.time_point_set,
                                            rule=N_line_old_limiting_rule)

    def P_line_new_limiting_rule(model, a, b, i, d, t):
        # the absolute value of line loading should be within the limit for all t
        return model.line_loading[a, b, i, d, t] <= model.line_loading_limit[a, b, i] * model.indicator_line[a, b, i]

    model.P_line_new_limit = pyo.Constraint(model.line_new_set * model.time_point_set,
                                            rule=P_line_new_limiting_rule)

    def N_line_new_limiting_rule(model, a, b, i, d, t):
        # the absolute value of line loading should be within the limit for all t
        return model.line_loading[a, b, i, d, t] >= -model.line_loading_limit[a, b, i] * model.indicator_line[a, b, i]

    model.N_line_new_limit = pyo.Constraint(model.line_new_set * model.time_point_set,
                                            rule=N_line_new_limiting_rule)

    def individual_line_old_limiting_rule(model, a, b, i, d, t):
        return model.line_loading[a, b, i, d, t] / model.base_power == model.line_B[a, b, i] * (
                model.bus_angle[a, d, t] - model.bus_angle[b, d, t])

    model.individual_line_old_limiting = pyo.Constraint(model.line_old_set * model.time_point_set,
                                                        rule=individual_line_old_limiting_rule)

    def P_individual_line_new_limiting_rule(model, a, b, i, d, t):
        return model.line_loading[a, b, i, d, t] / model.base_power - model.line_B[a, b, i] * (
                model.bus_angle[a, d, t] - model.bus_angle[b, d, t]) <= (1 - model.indicator_line[a, b, i]) * \
            model.M_new_line[a, b, i]

    model.P_individual_line_new_limiting = pyo.Constraint(model.line_new_set * model.time_point_set,
                                                          rule=P_individual_line_new_limiting_rule)

    def N_individual_line_new_limiting_rule(model, a, b, i, d, t):
        return model.line_loading[a, b, i, d, t] / model.base_power - model.line_B[a, b, i] * (
                model.bus_angle[a, d, t] - model.bus_angle[b, d, t]) >= - (1 - model.indicator_line[a, b, i]) * \
            model.M_new_line[a, b, i]

    model.N_individual_line_new_limiting = pyo.Constraint(model.line_new_set * model.time_point_set,
                                                          rule=N_individual_line_new_limiting_rule)

    # Bus angle constraints
    def slack_bus_angle_rule(model, d, t):
        return model.bus_angle[12, d, t] == 0

    model.slack_bus = pyo.Constraint(model.time_point_set,
                                     rule=slack_bus_angle_rule)  # voltage angle of slack bus is 0

    # Thermal generator constraints
    # Thermal generator capacity constraints for all t
    def generator_capacity_rule(model, b, g, d, t):
        return model.Pg[b, g, d, t] <= model.BxG_capacity[b, g] - model.P_reserve[b, g, d, t]  # generators

    model.BxG_capacity_limit = pyo.Constraint(model.BxG * model.time_point_set,
                                              rule=generator_capacity_rule)

    # Individual reserve generation capacity constraints at each RTP
    def reserve_individual_capacity_rule(model, b, g, d, t):
        return model.P_reserve[b, g, d, t] <= model.Pg[b, g, d, t]

    model.reserve_individual_capacity_limit = pyo.Constraint(model.BxG * model.time_point_set,
                                                             rule=reserve_individual_capacity_rule)

    # Reserve total generation constraints at each RTP
    # The combined reserve generation capacity should be 3% of total load and 5% of total wind capacity at each RTP
    def reserve_tot_capacity_rule(model, d, t):
        return sum(model.P_reserve[b, g, d, t] for (b, g) in model.BxG) == 0.03 * sum(
            model.P_load_peak[b, l] * model.LoadFactor[d, t] for (b, l) in model.BxL) + 0.05 * sum(
            model.Pw[b, w, d, t] for (b, w) in model.BxW_combined)

    model.reserve_tot_capacity_limit = pyo.Constraint(model.time_point_set,
                                                      rule=reserve_tot_capacity_rule)

    # ramp constraint for all transitions for P_reserve[t] (if Pg[t+1] >= Pg[t])
    def P_ramp_limit_rule_t1(model, b, g, d, t):
        return (model.Pg[b, g, d, t + 1] - model.Pg[b, g, d, t]) / model.rtp_duration[d, t] + model.P_reserve[
            b, g, d, t] / model.delivery_time <= model.BxG_ramp_limit[b, g]

    model.P_ramp_limit_t1 = pyo.Constraint(model.BxG * model.time_interval_set,
                                           rule=P_ramp_limit_rule_t1)

    # ramp constraint for all transitions for P_reserve[t] (if Pg[t+1] < Pg[t])
    def N_ramp_limit_rule_t1(model, b, g, d, t):
        return (model.Pg[b, g, d, t] - model.Pg[b, g, d, t + 1]) / model.rtp_duration[d, t] + model.P_reserve[
            b, g, d, t] / model.delivery_time <= model.BxG_ramp_limit[b, g]

    model.N_ramp_limit_t1 = pyo.Constraint(model.BxG * model.time_interval_set,
                                           rule=N_ramp_limit_rule_t1)

    # ramp constraint for all transitions for P_reserve[t+1] (if Pg[t+1] >= Pg[t])
    def P_ramp_limit_rule_t2(model, b, g, d, t):
        return (model.Pg[b, g, d, t + 1] - model.Pg[b, g, d, t]) / model.rtp_duration[d, t] + model.P_reserve[
            b, g, d, t + 1] / model.delivery_time <= model.BxG_ramp_limit[b, g]

    model.P_ramp_limit_t2 = pyo.Constraint(model.BxG * model.time_interval_set,
                                           rule=P_ramp_limit_rule_t2)

    # ramp constraint for all transitions for P_reserve[t+1] (if Pg[t+1] < Pg[t])
    def N_ramp_limit_rule_t2(model, b, g, d, t):
        return (model.Pg[b, g, d, t] - model.Pg[b, g, d, t + 1]) / model.rtp_duration[d, t] + model.P_reserve[
            b, g, d, t + 1] / model.delivery_time <= model.BxG_ramp_limit[b, g]

    model.N_ramp_limit_t2 = pyo.Constraint(model.BxG * model.time_interval_set,
                                           rule=N_ramp_limit_rule_t2)

    # Wind farm curtailment constraints
    def wind_curtailment_old_rule(model, b, w, d, t):
        return model.Pw[b, w, d, t] <= model.BxW_capacity[b, w] * model.WindFactor[d, t]

    model.wind_curtailment_old = pyo.Constraint(model.BxW_old * model.time_point_set,
                                                rule=wind_curtailment_old_rule)

    def wind_curtailment_new_rule(model, b, w, d, t):
        return model.Pw[b, w, d, t] <= model.construct_capacity_wind[b, w] * model.WindFactor[d, t]

    model.wind_curtailment_new = pyo.Constraint(model.BxW_new * model.time_point_set,
                                                rule=wind_curtailment_new_rule)

    def wind_investment_limit_rule(model, b, w):
        return model.construct_capacity_wind[b, w] <= model.BxW_capacity[b, w]

    model.wind_investment_limit = pyo.Constraint(model.BxW_new, rule=wind_investment_limit_rule)

    def baseline_wind_investment_rule(model):
        return sum(model.BxW_capacity[b, w] for (b, w) in model.BxW_old) + sum(
            model.construct_capacity_wind[b, w] for (b, w) in model.BxW_new) >= 0.25 * sum(
            model.P_load_peak[b, l] for (b, l) in model.BxL)

    if model.BxW_new != {}:  # if there is planned wind farm
        model.baseline_wind_investment = pyo.Constraint(rule=baseline_wind_investment_rule)
    else:
        pass

    # declare objective: minimizing the cost for all 24hours in all days
    def rule_totCost(model):
        Investment_cost = sum(
            model.line_invest_cost[a, b, i] * model.indicator_line[a, b, i] for (a, b, i) in model.line_new_set) + sum(
            model.BxW_invest_cost[b, w] * model.construct_capacity_wind[b, w] for (b, w) in model.BxW_new)
        Operation_cost = sum(sum(
            sum(model.BxG_cost_1[b, g, d, t] + model.BxG_cost_2[b, g, d, t] for (b, g) in model.BxG) + sum(
                model.VOLL[b, l] * 0.5 * (model.load_shedding[b, l, d, t] + model.load_shedding[b, l, d, t + 1]) *
                model.rtp_duration[d, t] for (b, l) in model.BxL) for t in range(model.rtp_per_day[d] - 1)) *
                             model.rd_weight[d] for d in model.rd_set)
        return Investment_cost + Operation_cost

    model.cost = pyo.Objective(rule=rule_totCost, sense=pyo.minimize)

    # print the time used for building the optimization model
    if timer == True:
        end_time = time.time()
        usedTime = end_time - start_time
        print('Time used for building the optimization model: ', usedTime)

    return model


def solveOpt(model, solver='gurobi', originalNetwork=None, plannedNetwork=None, timer=True):
    """
    This function is used to solve the optimization model for the TEP model or the operational cost model.
    :param model: built TEP or operational cost model
    :param solver: the choice of solver
    :param originalNetwork: Needed for updating the planned network --- string
    :param plannedNetwork: When enabled, the TEP model result will be saved to the excel file --- string
    :param timer: Binary variable indicating whether the timer is enabled
    :return: None
    """

    # set up the timer
    start_time = time.time()

    results = pyo.SolverFactory(solver).solve(model, tee=False)

    # for solving the planning model, the results should be saved to the excel file
    if plannedNetwork != None:
        # load the network data
        (net_bus, net_load, net_gen, net_line, net_poly_cost, net_ess,
         plan_wind, plan_line, plan_ess,
         net_base_power, net_delivery_time) = _loadNetwork(originalNetwork)

        new_line_dict, new_wind_dict, IC = metrics.investDecision(model)

        for (a, b, i) in new_line_dict.keys():
            net_line.loc[net_line.shape[0]] = {'from_bus': a, 'to_bus': b, 'B_pu': model.line_B[a, b, i],
                                               'flow_max_mw': model.line_loading_limit[a, b, i]}
        for (b, w) in new_wind_dict.keys():
            net_gen.loc[net_gen.shape[0]] = {'bus': b, 'type': 'wind', 'max_p_mw': new_wind_dict[(b, w)],
                                             'min_p_mw': 0}

        plan_wind = pd.DataFrame(
            columns=['name', 'bus', 'type', 'max_p_mw', 'min_p_mw', 'InvestCost_wind_dollar_per_mw'])
        plan_line = pd.DataFrame(columns=['name', 'from_bus', 'to_bus', 'B_pu', 'flow_max_mw',
                                          'InvestCost_Mdollar'])
        plan_ess = pd.DataFrame(columns=[])

        # create the excel file for the planned network
        with pd.ExcelWriter(f'{plannedNetwork}.xlsx') as writer:
            # write the results to excel file
            net_bus.to_excel(writer, 'Bus', index=False)
            net_load.to_excel(writer, 'Load', index=False)
            net_gen.to_excel(writer, 'Gen', index=False)
            net_poly_cost.to_excel(writer, 'PolyCost', index=False)
            plan_wind.to_excel(writer, 'GenPlan', index=False)
            net_line.to_excel(writer, 'Line', index=False)
            plan_line.to_excel(writer, 'LinePlan', index=False)
            net_ess.to_excel(writer, 'Ess', index=False)
            plan_ess.to_excel(writer, 'EssPlan', index=False)

    # print the time used for solving the optimization model
    if timer == True:
        end_time = time.time()
        usedTime = end_time - start_time
        print('Time used for solving the optimization model: ', usedTime)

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
