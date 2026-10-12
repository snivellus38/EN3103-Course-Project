"""Physical constants, reference states and unit helpers.

Constants follow CODATA 2018 (F and R are exact in the revised SI). Molar masses
use IUPAC standard atomic weights. The thermodynamic standard state is
p° = 1 bar (IUPAC); all pressures in this package are absolute and in bar.
"""

FARADAY = 96485.33212  # C/mol, F = N_A * e (exact)
R_GAS = 8.314462618  # J/(mol K), R = N_A * k (exact)
N_ELECTRONS = 2  # electrons transferred per H2 in H2O -> H2 + 1/2 O2

T_REF = 298.15  # K, thermochemical reference temperature
P_REF = 1.0  # bar, standard-state pressure
T_ZERO_CELSIUS = 273.15  # K

M_H2 = 2.01588e-3  # kg/mol
M_O2 = 31.9988e-3  # kg/mol
M_H2O = 18.01528e-3  # kg/mol


def celsius_to_kelvin(t_c):
    return t_c + T_ZERO_CELSIUS


def kelvin_to_celsius(t_k):
    return t_k - T_ZERO_CELSIUS
