"""elyzer: voltage-loss analysis of water electrolyzers.

Modules map onto the project plan (plan.md, section 3):

* ``constants``      physical constants and reference states
* ``thermo``         Module A: reversible and thermoneutral voltages, heat balance
* ``kinetics``       Module B: Butler-Volmer equation and its limits, Tafel and Arrhenius fits
* ``ohmic``          Module C: membrane conductivity, area-specific resistance, HFR analysis
* ``mass_transport`` Module D: concentration overpotentials, shape classes, remainder analysis
* ``identifiability`` structural identifiability, information criteria, uncertainty combination
* ``datasets``       loaders that bring raw datasets into the per-cell schema
* ``plotting``       shared figure style
* ``cell_model``     Module E: cell-voltage model as a sum of terms; the fitting protocols
* ``fitting``        Module E: bounded least squares, covariance, profile likelihood, delta method
* ``insilico``       ID-2: in-silico study of what each measurement buys (recovery and coverage)
* ``ground_truth``   ID-3: protocols tested against D9 half-cells and HFR; cell-to-cell spread of D2
* ``decomposition``  ID-4, WE-14, WE-15: voltage-loss breakdown with its uncertainty budget
* ``efficiency``     Module F: specific consumption, efficiencies, Faradaic bound, heat duty, scale-up, loss ledger
* ``energy``         WE-17, WE-18: energy, efficiency and heat of the D1 stack; thermoneutral current density with its
                     budget; a 1 MW stack
* ``impedance``      WE-24a: impedance against the polarization curve; impedance breakdowns integrated from i > 0
* ``pressure``       WE-12, WE-25: cathode pressure (D7) and electrochemical vs mechanical compression
* ``benchmarks``     WE-20: DOE targets as equivalent cell voltages; the voltage budget of D1
* ``heat_balance``   WE-26: measured heat balance of D1 from its water temperatures
"""

__version__ = "1.0.0"
