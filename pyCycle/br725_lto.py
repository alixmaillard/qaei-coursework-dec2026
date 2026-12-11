"""BR725 sea-level static LTO points (off-design). Needs br725_takeoff.py."""
import openmdao.api as om
import pycycle.api as pyc

from SUBMISSION.pyCycle.br725_takeoff import (BR725, BPR, DP4, DP6, RATED_THRUST_N, FAN_PR,
                           FAN_EFF, HPC_PR, HPC_EFF, HPT_EFF, LPT_EFF)

T4_DESIGN_K = 1600.0     # chosen from the take-off trials

# Throttle down in small steps so each solve starts near the last one
THRUST_FRACTIONS = [1.0, 0.925, 0.85, 0.70, 0.55, 0.42, 0.30, 0.22, 0.15, 0.10, 0.07]
# Databank fuel flow [kg/s per engine] at the four LTO settings
DATABANK_WF = {1.0: 0.789, 0.85: 0.650, 0.30: 0.221, 0.07: 0.085}

class SeaLevelLTO(pyc.MPCycle):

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

        # ---- Off-design: same engine, throttled back, sea-level static ----
        self.pyc_add_pnt('OD', BR725(design=False, thermo_method='CEA',
                                     throttle_mode='percent_thrust'))
        self.set_input_defaults('OD.fc.MN', 0.001)
        self.set_input_defaults('OD.fc.alt', 0.0, units='ft')
        self.set_input_defaults('OD.fc.dTs', 0.0, units='degR')
        self.pyc_use_default_des_od_conns()
        self.pyc_connect_des_od('core_nozz.Throat:stat:area', 'balance.rhs:W')
        self.pyc_connect_des_od('byp_nozz.Throat:stat:area', 'balance.rhs:BPR')

        super().setup()


if __name__ == "__main__":
    prob = om.Problem()
    prob.model = SeaLevelLTO()
    prob.setup()

    for name, value in {'fan.PR': FAN_PR, 'fan.eff': FAN_EFF, 'hpc.PR': HPC_PR,
                        'hpc.eff': HPC_EFF, 'hpt.eff': HPT_EFF,
                        'lpt.eff': LPT_EFF, 'fc.MN': 0.001}.items():
        prob.set_val('DESIGN.' + name, value)
    prob.set_val('DESIGN.fc.alt', 0.0, units='ft')
    prob.set_val('DESIGN.Fn_DES', RATED_THRUST_N, units='N')
    prob.set_val('DESIGN.T4_MAX', T4_DESIGN_K, units='K')
    prob.set_val('OD.Fn_max', RATED_THRUST_N, units='N')

    # Initial guesses
    for name, value in {'DESIGN.balance.FAR': 0.025, 'DESIGN.balance.W': 520.0,
                        'DESIGN.balance.lpt_PR': 4.0, 'DESIGN.balance.hpt_PR': 4.0,
                        'DESIGN.fc.balance.Pt': 14.7, 'DESIGN.fc.balance.Tt': 518.67,
                        'OD.balance.FAR': 0.025, 'OD.balance.W': 520.0,
                        'OD.balance.BPR': BPR, 'OD.balance.lp_Nmech': 4666.0,
                        'OD.balance.hp_Nmech': 14705.0, 'OD.hpt.PR': 4.0,
                        'OD.lpt.PR': 4.0, 'OD.fan.map.RlineMap': 2.0,
                        'OD.hpc.map.RlineMap': 2.0}.items():
        prob[name] = value

    prob.set_solver_print(level=-1)

    def get(name, units=None):
        return float(prob.get_val(name, units=units)[0])

    print("Thrust   Wf [kg/s]  Databank   Error   T3 [K]  P3 [kPa]    BPR  Solved?")
    for frac in THRUST_FRACTIONS:
        prob.set_val('OD.PC', frac)
        prob.run_model()

        # Independent convergence checks (pyCycle does not stop on failure)
        solved = (
            abs(get('OD.perf.Fn', 'N') / (frac * RATED_THRUST_N) - 1) < 1e-4
            and abs(get('OD.core_nozz.Throat:stat:area')
                    / get('DESIGN.core_nozz.Throat:stat:area') - 1) < 1e-4
            and abs(get('OD.byp_nozz.Throat:stat:area')
                    / get('DESIGN.byp_nozz.Throat:stat:area') - 1) < 1e-4
            and abs(get('OD.lp_shaft.pwr_net', 'hp')) < 1.0
            and abs(get('OD.hp_shaft.pwr_net', 'hp')) < 1.0
        )

        wf = get('OD.burner.Wfuel', 'kg/s')
        ref = DATABANK_WF.get(frac)
        ref_txt = f"{ref:8.3f}  {100 * (wf / ref - 1):+6.1f}%" if ref else " " * 17
        print(f"{100 * frac:5.1f}%  {wf:9.3f}  {ref_txt}  "
              f"{get('OD.hpc.Fl_O:tot:T', 'K'):6.1f}  "
              f"{get('OD.hpc.Fl_O:tot:P', 'Pa') / 1000:8.1f}  "
              f"{get('OD.splitter.BPR'):5.2f}  {'yes' if solved else 'NO'}", flush=True)
