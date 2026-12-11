"""BR725 model, sea-level static take-off DESIGN point only.

Adapted from pyCycle's example_cycles/high_bypass_turbofan.py.
The LP compressor is removed: the BR725 has a fan, 10-stage HPC,
2-stage HPT and 3-stage LPT.
"""
import openmdao.api as om
import pycycle.api as pyc

# ---- Tutorial data card ----------------------------------------------------
RATED_THRUST_N = 75_700.0
BPR = 4.4
OPR = 26.2
FUEL_FLOW_TO = 0.789      # kg/s per engine, used only as a CHECK

# ---- ASSUMED values (justify or change these) ------------------------------
FAN_PR = 1.70
FAN_EFF = 0.89
HPC_EFF = 0.86
HPT_EFF = 0.89
LPT_EFF = 0.90
T4_VALUES_K = [1500.0, 1600.0, 1700.0]   # turbine inlet temperature trials

DP4, DP6 = 0.0048, 0.0101                # duct losses (from the example)
HPC_PR = OPR / (FAN_PR * (1 - DP4) * (1 - DP6))

class BR725(pyc.Cycle):

    def initialize(self):
        # Initialize the model here by setting option variables such as a switch for design vs off-des cases
        self.options.declare('throttle_mode', default='T4', values=['T4', 'percent_thrust'])

        super().initialize()


    def setup(self):
        #Setup the problem by including all the relavant components here - comp, burner, turbine etc

        #Create any relavent short hands here:
        design = self.options['design']

        USE_TABULAR = False
        if USE_TABULAR:
            self.options['thermo_method'] = 'TABULAR'
            self.options['thermo_data'] = pyc.AIR_JETA_TAB_SPEC
            FUEL_TYPE = 'FAR'
        else:
            self.options['thermo_method'] = 'CEA'
            self.options['thermo_data'] = pyc.species_data.janaf
            FUEL_TYPE = 'Jet-A(g)'


        #Add subsystems to build the engine deck:
        self.add_subsystem('fc', pyc.FlightConditions())
        self.add_subsystem('inlet', pyc.Inlet())

        # Note variable promotion for the fan --
        # the LP spool speed and the fan speed are INPUTS that are promoted:
        # Note here that promotion aliases are used. Here Nmech is being aliased to LP_Nmech
        # check out: https://openmdao.org/newdocs/versions/latest/features/core_features/working_with_groups/add_subsystem.html?highlight=alias
        self.add_subsystem('fan', pyc.Compressor(map_data=pyc.FanMap,
                                        bleed_names=[], map_extrap=True), promotes_inputs=[('Nmech','LP_Nmech')])
        self.add_subsystem('splitter', pyc.Splitter())
        self.add_subsystem('duct4', pyc.Duct())
        self.add_subsystem('duct6', pyc.Duct())
        self.add_subsystem('hpc', pyc.Compressor(map_data=pyc.HPCMap,
                                        bleed_names=['cool1','cool2','cust'], map_extrap=True),promotes_inputs=[('Nmech','HP_Nmech')])
        self.add_subsystem('bld3', pyc.BleedOut(bleed_names=['cool3','cool4']))
        self.add_subsystem('burner', pyc.Combustor(fuel_type=FUEL_TYPE))
        self.add_subsystem('hpt', pyc.Turbine(map_data=pyc.HPTMap,
                                        bleed_names=['cool3','cool4'], map_extrap=True),promotes_inputs=[('Nmech','HP_Nmech')])
        self.add_subsystem('duct11', pyc.Duct())
        self.add_subsystem('lpt', pyc.Turbine(map_data=pyc.LPTMap,
                                        bleed_names=['cool1','cool2'], map_extrap=True),promotes_inputs=[('Nmech','LP_Nmech')])
        self.add_subsystem('duct13', pyc.Duct())
        self.add_subsystem('core_nozz', pyc.Nozzle(nozzType='CV', lossCoef='Cv'))

        self.add_subsystem('byp_bld', pyc.BleedOut(bleed_names=['bypBld']))
        self.add_subsystem('duct15', pyc.Duct())
        self.add_subsystem('byp_nozz', pyc.Nozzle(nozzType='CV', lossCoef='Cv'))

        #Create shaft instances. LP shaft: fan + LPT only (no booster)
        self.add_subsystem('lp_shaft', pyc.Shaft(num_ports=2),promotes_inputs=[('Nmech','LP_Nmech')])
        self.add_subsystem('hp_shaft', pyc.Shaft(num_ports=2),promotes_inputs=[('Nmech','HP_Nmech')])
        self.add_subsystem('perf', pyc.Performance(num_nozzles=2, num_burners=1))

        # Now use the explicit connect method to make connections -- connect(<from>, <to>)

        #Connect the inputs to perf group
        self.connect('inlet.Fl_O:tot:P', 'perf.Pt2')
        self.connect('hpc.Fl_O:tot:P', 'perf.Pt3')
        self.connect('burner.Wfuel', 'perf.Wfuel_0')
        self.connect('inlet.F_ram', 'perf.ram_drag')
        self.connect('core_nozz.Fg', 'perf.Fg_0')
        self.connect('byp_nozz.Fg', 'perf.Fg_1')

        #LP-shaft connections
        self.connect('fan.trq', 'lp_shaft.trq_0')
        self.connect('lpt.trq', 'lp_shaft.trq_1')
        #HP-shaft connections
        self.connect('hpc.trq', 'hp_shaft.trq_0')
        self.connect('hpt.trq', 'hp_shaft.trq_1')
        #Ideally expanding flow by conneting flight condition static pressure to nozzle exhaust pressure
        self.connect('fc.Fl_O:stat:P', 'core_nozz.Ps_exhaust')
        self.connect('fc.Fl_O:stat:P', 'byp_nozz.Ps_exhaust')

        #Create a balance component
        # Balances can be a bit confusing, here's some explanation -
        #   State Variables:
        #           (W)        Inlet mass flow rate to implictly balance thrust
        #                      LHS: perf.Fn  == RHS: Thrust requirement (set when TF is instantiated)
        #
        #           (FAR)      Fuel-air ratio to balance Tt4
        #                      LHS: burner.Fl_O:tot:T  == RHS: Tt4 target (set when TF is instantiated)
        #
        #           (lpt_PR)   LPT press ratio to balance shaft power on the low spool
        #           (hpt_PR)   HPT press ratio to balance shaft power on the high spool
        # Ref: look at the XDSM diagrams in the pyCycle paper and this:
        # http://openmdao.org/newdocs/versions/latest/features/building_blocks/components/balance_comp.html

        balance = self.add_subsystem('balance', om.BalanceComp())
        if design:
            balance.add_balance('W', units='lbm/s', eq_units='lbf')
            #Here balance.W is implicit state variable that is the OUTPUT of balance object
            self.connect('balance.W', 'fc.W') #Connect the output of balance to the relevant input
            self.connect('perf.Fn', 'balance.lhs:W')       #This statement makes perf.Fn the LHS of the balance eqn.
            self.promotes('balance', inputs=[('rhs:W', 'Fn_DES')])

            balance.add_balance('FAR', eq_units='degR', lower=1e-4, val=.017)
            self.connect('balance.FAR', 'burner.Fl_I:FAR')
            self.connect('burner.Fl_O:tot:T', 'balance.lhs:FAR')
            self.promotes('balance', inputs=[('rhs:FAR', 'T4_MAX')])

            # Note that for the following two balances the mult val is set to -1 so that the NET torque is zero
            balance.add_balance('lpt_PR', val=1.5, lower=1.001, upper=8,
                                eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.lpt_PR', 'lpt.PR')
            self.connect('lp_shaft.pwr_in_real', 'balance.lhs:lpt_PR')
            self.connect('lp_shaft.pwr_out_real', 'balance.rhs:lpt_PR')

            balance.add_balance('hpt_PR', val=1.5, lower=1.001, upper=8,
                                eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.hpt_PR', 'hpt.PR')
            self.connect('hp_shaft.pwr_in_real', 'balance.lhs:hpt_PR')
            self.connect('hp_shaft.pwr_out_real', 'balance.rhs:hpt_PR')

        else:

            #In OFF-DESIGN mode we need to redefine the balances:
            #   State Variables:
            #           (W)        Inlet mass flow rate to balance core flow area
            #                      LHS: core_nozz.Throat:stat:area == Area from DESIGN calculation
            #
            #           (FAR)      Fuel-air ratio to balance Thrust req.
            #                      LHS: perf.Fn  == RHS: Thrust requirement (set when TF is instantiated)
            #
            #           (BPR)      Bypass ratio to balance byp. noz. area
            #                      LHS: byp_nozz.Throat:stat:area == Area from DESIGN calculation
            #
            #           (lp_Nmech)   LP spool speed to balance shaft power on the low spool
            #           (hp_Nmech)   HP spool speed to balance shaft power on the high spool

            if self.options['throttle_mode'] == 'T4':
                balance.add_balance('FAR', val=0.017, lower=1e-4, eq_units='degR')
                self.connect('balance.FAR', 'burner.Fl_I:FAR')
                self.connect('burner.Fl_O:tot:T', 'balance.lhs:FAR')
                self.promotes('balance', inputs=[('rhs:FAR', 'T4_MAX')])

            elif self.options['throttle_mode'] == 'percent_thrust':
                balance.add_balance('FAR', val=0.017, lower=1e-4, eq_units='lbf', use_mult=True)
                self.connect('balance.FAR', 'burner.Fl_I:FAR')
                self.connect('perf.Fn', 'balance.rhs:FAR')
                self.promotes('balance', inputs=[('mult:FAR', 'PC'), ('lhs:FAR', 'Fn_max')])


            balance.add_balance('W', units='lbm/s', lower=10., upper=1000., eq_units='inch**2')
            self.connect('balance.W', 'fc.W')
            self.connect('core_nozz.Throat:stat:area', 'balance.lhs:W')

            balance.add_balance('BPR', lower=2., upper=25., eq_units='inch**2')
            self.connect('balance.BPR', 'splitter.BPR')
            self.connect('byp_nozz.Throat:stat:area', 'balance.lhs:BPR')

            # Again for the following two balances the mult val is set to -1 so that the NET torque is zero
            balance.add_balance('lp_Nmech', val=1.5, units='rpm', lower=500., eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.lp_Nmech', 'LP_Nmech')
            self.connect('lp_shaft.pwr_in_real', 'balance.lhs:lp_Nmech')
            self.connect('lp_shaft.pwr_out_real', 'balance.rhs:lp_Nmech')

            balance.add_balance('hp_Nmech', val=1.5, units='rpm', lower=500., eq_units='hp', use_mult=True, mult_val=-1)
            self.connect('balance.hp_Nmech', 'HP_Nmech')
            self.connect('hp_shaft.pwr_in_real', 'balance.lhs:hp_Nmech')
            self.connect('hp_shaft.pwr_out_real', 'balance.rhs:hp_Nmech')

            # Specify the order in which the subsystems are executed:

            # self.set_order(['balance', 'fc', 'inlet', 'fan', 'splitter', 'duct4', 'lpc', 'duct6', 'hpc', 'bld3', 'burner', 'hpt', 'duct11',
            #                 'lpt', 'duct13', 'core_nozz', 'byp_bld', 'duct15', 'byp_nozz', 'lp_shaft', 'hp_shaft', 'perf'])

        # Set up all the flow connections:
        self.pyc_connect_flow('fc.Fl_O', 'inlet.Fl_I')
        self.pyc_connect_flow('inlet.Fl_O', 'fan.Fl_I')
        self.pyc_connect_flow('fan.Fl_O', 'splitter.Fl_I')
        self.pyc_connect_flow('splitter.Fl_O1', 'duct4.Fl_I')
        self.pyc_connect_flow('duct4.Fl_O', 'duct6.Fl_I')
        self.pyc_connect_flow('duct6.Fl_O', 'hpc.Fl_I')
        self.pyc_connect_flow('hpc.Fl_O', 'bld3.Fl_I')
        self.pyc_connect_flow('bld3.Fl_O', 'burner.Fl_I')
        self.pyc_connect_flow('burner.Fl_O', 'hpt.Fl_I')
        self.pyc_connect_flow('hpt.Fl_O', 'duct11.Fl_I')
        self.pyc_connect_flow('duct11.Fl_O', 'lpt.Fl_I')
        self.pyc_connect_flow('lpt.Fl_O', 'duct13.Fl_I')
        self.pyc_connect_flow('duct13.Fl_O','core_nozz.Fl_I')
        self.pyc_connect_flow('splitter.Fl_O2', 'byp_bld.Fl_I')
        self.pyc_connect_flow('byp_bld.Fl_O', 'duct15.Fl_I')
        self.pyc_connect_flow('duct15.Fl_O', 'byp_nozz.Fl_I')

        #Bleed flows:
        self.pyc_connect_flow('hpc.cool1', 'lpt.cool1', connect_stat=False)
        self.pyc_connect_flow('hpc.cool2', 'lpt.cool2', connect_stat=False)
        self.pyc_connect_flow('bld3.cool3', 'hpt.cool3', connect_stat=False)
        self.pyc_connect_flow('bld3.cool4', 'hpt.cool4', connect_stat=False)

        #Specify solver settings:
        newton = self.nonlinear_solver = om.NewtonSolver()
        newton.options['atol'] = 1e-8

        # set this very small, so it never activates and we rely on atol
        newton.options['rtol'] = 1e-99
        newton.options['iprint'] = 2
        newton.options['maxiter'] = 50
        newton.options['solve_subsystems'] = True
        newton.options['max_sub_solves'] = 1000
        newton.options['reraise_child_analysiserror'] = False
        # ls = newton.linesearch = BoundsEnforceLS()
        ls = newton.linesearch = om.ArmijoGoldsteinLS()
        ls.options['maxiter'] = 3
        ls.options['rho'] = 0.75
        # ls.options['print_bound_enforce'] = True

        self.linear_solver = om.DirectSolver()

        super().setup()


class SeaLevelTakeoff(pyc.MPCycle):

    def setup(self):
        self.pyc_add_pnt('DESIGN', BR725(thermo_method='CEA'))

        # Station Mach numbers and spool speeds: kept from the example
        for name, value in {
            'inlet.MN': 0.751, 'fan.MN': 0.4578, 'splitter.MN1': 0.3104,
            'splitter.MN2': 0.4518, 'duct4.MN': 0.3121, 'duct6.MN': 0.3563,
            'hpc.MN': 0.2442, 'bld3.MN': 0.30, 'burner.MN': 0.1025,
            'hpt.MN': 0.365, 'duct11.MN': 0.3063, 'lpt.MN': 0.4127,
            'duct13.MN': 0.4463, 'byp_bld.MN': 0.4489, 'duct15.MN': 0.4589,
        }.items():
            self.set_input_defaults('DESIGN.' + name, value)
        self.set_input_defaults('DESIGN.splitter.BPR', BPR)
        self.set_input_defaults('DESIGN.LP_Nmech', 4666.1, units='rpm')
        self.set_input_defaults('DESIGN.HP_Nmech', 14705.7, units='rpm')

        # Losses and cooling flows: kept from the example (ASSUMED).
        # Customer bleed and power offtake set to zero for a test-bed point.
        for name, value in {
            'inlet.ram_recovery': 0.999, 'duct4.dPqP': DP4, 'duct6.dPqP': DP6,
            'burner.dPqP': 0.054, 'duct11.dPqP': 0.0051,
            'duct13.dPqP': 0.0107, 'duct15.dPqP': 0.0149,
            'core_nozz.Cv': 0.9933, 'byp_nozz.Cv': 0.9939,
            'byp_bld.bypBld:frac_W': 0.005,
            'hpc.cool1:frac_W': 0.050708, 'hpc.cool1:frac_P': 0.5,
            'hpc.cool1:frac_work': 0.5, 'hpc.cool2:frac_W': 0.020274,
            'hpc.cool2:frac_P': 0.55, 'hpc.cool2:frac_work': 0.5,
            'bld3.cool3:frac_W': 0.067214, 'bld3.cool4:frac_W': 0.101256,
            'hpc.cust:frac_P': 0.5, 'hpc.cust:frac_work': 0.5,
            'hpc.cust:frac_W': 0.0,
            'hpt.cool3:frac_P': 1.0, 'hpt.cool4:frac_P': 0.0,
            'lpt.cool1:frac_P': 1.0, 'lpt.cool2:frac_P': 0.0,
        }.items():
            self.pyc_add_cycle_param(name, value)
        self.pyc_add_cycle_param('hp_shaft.HPX', 0.0, units='hp')

        super().setup()


if __name__ == "__main__":
    prob = om.Problem()
    prob.model = SeaLevelTakeoff()
    prob.setup()

    prob.set_val('DESIGN.fan.PR', FAN_PR)
    prob.set_val('DESIGN.fan.eff', FAN_EFF)
    prob.set_val('DESIGN.hpc.PR', HPC_PR)
    prob.set_val('DESIGN.hpc.eff', HPC_EFF)
    prob.set_val('DESIGN.hpt.eff', HPT_EFF)
    prob.set_val('DESIGN.lpt.eff', LPT_EFF)

    prob.set_val('DESIGN.fc.alt', 0.0, units='ft')
    prob.set_val('DESIGN.fc.MN', 0.001)          # "static"
    prob.set_val('DESIGN.Fn_DES', RATED_THRUST_N, units='N')

    # Initial guesses
    prob['DESIGN.balance.FAR'] = 0.025
    prob['DESIGN.balance.W'] = 450.0             # lbm/s
    prob['DESIGN.balance.lpt_PR'] = 4.0
    prob['DESIGN.balance.hpt_PR'] = 4.0
    prob['DESIGN.fc.balance.Pt'] = 14.7          # psi
    prob['DESIGN.fc.balance.Tt'] = 518.67        # degR

    prob.set_solver_print(level=-1)
    prob.set_solver_print(level=2, depth=1)

    results = []
    for t4 in T4_VALUES_K:
        prob.set_val('DESIGN.T4_MAX', t4, units='K')
        prob.run_model()

        def get(name, units=None):
            return float(prob.get_val('DESIGN.' + name, units=units)[0])

        results.append((
            t4,
            get('perf.Fn', 'N') / 1000.0,
            get('burner.Wfuel', 'kg/s'),
            get('hpc.Fl_O:tot:T', 'K'),
            get('hpc.Fl_O:tot:P', 'Pa') / 1000.0,
            get('perf.OPR'),
            get('inlet.Fl_O:stat:W', 'kg/s'),
        ))

    print("\nBR725 SEA-LEVEL STATIC TAKE-OFF")
    print("T4 [K]  Fn [kN]  Wf [kg/s]  Wf error  T3 [K]  P3 [kPa]   OPR  Air [kg/s]")
    for t4, fn, wf, t3, p3, opr, air in results:
        print(f"{t4:6.0f}  {fn:7.2f}  {wf:9.3f}  {100 * (wf / FUEL_FLOW_TO - 1):+7.1f}%"
              f"  {t3:6.1f}  {p3:8.1f}  {opr:5.2f}  {air:8.1f}")
