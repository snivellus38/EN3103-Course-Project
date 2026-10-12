"""elyzer: voltage-loss analysis of water electrolyzers.

Modules map onto the project plan (plan.md, section 3):

* ``constants``      physical constants and reference states
* ``thermo``         Module A: reversible and thermoneutral voltages, heat balance
* ``datasets``       loaders that bring raw datasets into the per-cell schema
* ``plotting``       shared figure style
* ``kinetics``, ``ohmic``, ``mass_transport``, ``cell_model``, ``fitting``,
  ``identifiability``, ``efficiency``  Modules B-F (milestones M2-M4)
"""

__version__ = "0.1.0"
