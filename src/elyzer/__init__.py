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
* ``cell_model``, ``fitting``, ``efficiency``  Modules E and F (milestones M3, M4)
"""

__version__ = "0.1.0"
