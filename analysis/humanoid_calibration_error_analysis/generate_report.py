# =====================================================================
# mfocals_error_budget.py
# ---------------------------------------------------------------------
# MFOCALS end-effector error budget calculator for a 7-DoF humanoid arm.
#
# This script is the quantitative artifact of the MFOCALS framework.
# It computes Tool Center Point (TCP) position error from joint-level
# angular residuals, aggregates all error sources through Root-Sum-Square
# (RSS) analysis, and ranks calibration stages by their leverage on
# end-effector accuracy.
#
# The accompanying paper describes the methodology and calibration
# process architecture; this script executes the numerical model.
#   "Applying Model-Based Cyber-Physical Systems Engineering
#    to Humanoid Calibration" (SMC 2026, submission 945).
#
# HOW TO RUN
#   python3 mfocals_error_budget.py   (Python 3 only, no packages needed)
# =====================================================================

import math


# =====================================================================
# PARAMETERS — edit this section to adapt the model to a different arm
# =====================================================================

# -- Arm geometry: lever-arm distance from each joint group to the TCP --
L_SHOULDER_MM = 790.0   # shoulder group  (3 joints)
L_ELBOW_MM    = 460.0   # elbow joint     (1 joint)
L_WRIST_MM    = 190.0   # wrist group     (3 joints)

# -- System-level end-effector accuracy requirement --
REQUIREMENT_MM = 5.0    # maximum allowable TCP error (mm RMS)

# -- Tolerance for self-check comparisons (accounts for rounding) --
VERIFY_TOL_MM = 0.01    # mm

# -- Table I: error sources and their angular magnitudes --
# Each row defines one error source:
#   (name, unit, magnitude, reference_tcp_mm, process_code)
#
#   unit          "deg" | "arcmin" | "arcsec" | None
#   magnitude     value in that unit, or None if not angle-derivable
#   reference_tcp expected TCP impact in mm (used for self-check)
#   process_code  calibration process step that governs this source
#
# Notes:
#   M2  Electrical angle misalignment is ±0.01 rad at the motor shaft.
#       Divided by gear ratio ~115 gives ~0.005 deg at the joint output.
#   M5  Cogging ripple is a torque-driven effect; converting it to an
#       equivalent angle requires motor torque and joint stiffness data
#       that are not expressed as a single angle here.
TABLE_I = [
    # Motor level (applies across all 7 joints)
    ("Comm. encoder eccentricity",  "deg",    0.010, 0.26, "M1"),
    ("Electrical angle misalign.",  "deg",    0.005, 0.13, "M2"),
    ("Cogging ripple",              None,     None,  0.03, "M5"),
    # Geared motor / joint level (applies across all 7 joints)
    ("Output encoder eccentricity", "deg",    0.010, 0.26, "G1"),
    ("Encoder zero offset",         "deg",    0.010, 0.26, "G3"),
    ("Backlash (lower bound)",      "arcmin", 0.5,   0.22, "G4"),
    ("Backlash (upper bound)",      "arcmin", 1.5,   0.65, "G4"),
    ("Transmission error (lower)",  "arcsec", 10.0,  0.07, "G5"),
    ("Transmission error (upper)",  "arcsec", 30.0,  0.22, "G5"),
]

# -- Table II: consolidated residuals for the system-level RSS budget --
# Seven categories collapse the 16 Table I sources. Each residual is the
# representative value for that category after engineering consolidation.
#   (category name, residual mm, governing calibration process steps)
ERROR_CATEGORIES = [
    ("Encoder sensing",       0.48, "M1, M2, G1, G3"),
    ("Cogging ripple",        0.03, "M5"),
    ("Backlash",              0.22, "G4"),
    ("Transmission error",    0.06, "G5"),
    ("Structural deflection", 0.50, "G6, L6, L8"),
    ("DH kinematic",          1.50, "L3"),
    ("Assembly offset",       0.20, "S2"),
]


# =====================================================================
# EQUATIONS
# =====================================================================

def deg_to_rad(degrees):
    return degrees * math.pi / 180.0

def arcmin_to_rad(arcmin):
    return deg_to_rad(arcmin / 60.0)

def arcsec_to_rad(arcsec):
    return deg_to_rad(arcsec / 3600.0)


def tcp_from_angle(L_mm, dtheta_rad):
    """
    Eq. 1 — single-joint TCP impact.
    An angular residual dtheta at a joint with lever arm L propagates
    to a position error at the TCP: delta_p = L * delta_theta.
    """
    return L_mm * dtheta_rad


def tcp_aggregated(dtheta_rad):
    """
    Eq. 2 — full-arm TCP impact for a uniform per-joint angular residual.
    RSS-combines all 7 joints grouped by shoulder / elbow / wrist:
        delta_p_total = sqrt( 3*dp_sh^2 + dp_el^2 + 3*dp_wr^2 )
    where dp_x = L_x * dtheta_rad for each group.
    """
    dp_sh = L_SHOULDER_MM * dtheta_rad
    dp_el = L_ELBOW_MM    * dtheta_rad
    dp_wr = L_WRIST_MM    * dtheta_rad
    return math.sqrt(3*dp_sh**2 + dp_el**2 + 3*dp_wr**2)


def e_dh(e_link, e_axis_misalign, e_axis_offset):
    """
    Eq. 3 — DH kinematic residual.
    Combines link length, axis misalignment, and axis offset errors
    into a single DH residual via RSS.
    """
    return math.sqrt(e_link**2 + e_axis_misalign**2 + e_axis_offset**2)


def rss(residuals):
    """
    Eq. 4 / 5 — system-level RSS.
    Aggregates independent residual categories into one end-effector
    error estimate: e_RSS = sqrt( sum of e_i^2 ).
    """
    return math.sqrt(sum(e**2 for e in residuals))


def linear_sum(residuals):
    """
    Worst-case linear sum — adds all residuals directly.
    Always >= RSS; represents the fully correlated upper bound.
    """
    return sum(residuals)


def sensitivity(e_i, e_rss):
    """Eq. 6 — sensitivity of the RSS total to category i: S_i = e_i / e_RSS."""
    return e_i / e_rss


def variance_share(e_i, residuals):
    """Eq. 7 — fraction of total variance from category i: e_i^2 / sum(e_j^2)."""
    return e_i**2 / sum(e**2 for e in residuals)


# =====================================================================
# OUTPUT
# =====================================================================

def _to_tcp(unit, magnitude):
    """Convert an angular magnitude in the given unit to TCP impact (mm)."""
    if unit == "deg":    return tcp_aggregated(deg_to_rad(magnitude))
    if unit == "arcmin": return tcp_aggregated(arcmin_to_rad(magnitude))
    if unit == "arcsec": return tcp_aggregated(arcsec_to_rad(magnitude))
    return None


def print_table1():
    print("=" * 72)
    print("TABLE I  —  TCP impact per error source  (Eq. 1 + 2)")
    print(f"  Arm: shoulder={L_SHOULDER_MM:.0f} mm | "
          f"elbow={L_ELBOW_MM:.0f} mm | wrist={L_WRIST_MM:.0f} mm")
    print("=" * 72)
    print(f"  {'Source':<30} {'TCP (mm)':>9} {'Ref':>6}  Check  Process")
    print("-" * 72)

    all_ok = True
    for name, unit, magnitude, ref_tcp, process in TABLE_I:
        computed = _to_tcp(unit, magnitude)
        if computed is None:
            print(f"  {name:<30} {'N/A':>9} {ref_tcp:>6.2f}  N/A    {process}")
            continue
        ok = abs(computed - ref_tcp) <= VERIFY_TOL_MM
        all_ok = all_ok and ok
        mark = "OK " if ok else "XX "
        print(f"  {name:<30} {computed:>9.4f} {ref_tcp:>6.2f}  {mark}   {process}")

    print()
    print("  " + ("All angle-based rows verified." if all_ok
                  else "MISMATCH — check XX rows above."))
    print()


def print_table2():
    names     = [r[0] for r in ERROR_CATEGORIES]
    residuals = [r[1] for r in ERROR_CATEGORIES]
    processes = [r[2] for r in ERROR_CATEGORIES]

    sum_sq = sum(e**2 for e in residuals)
    e_rss  = rss(residuals)
    lin    = linear_sum(residuals)

    print("=" * 68)
    print("TABLE II  —  Consolidated RSS error budget  (Eq. 3 – 5)")
    print("=" * 68)
    print(f"{'#':>2}  {'Category':<22} {'Resid (mm)':>10} {'Resid²':>8}  Process")
    for i, (n, e, p) in enumerate(zip(names, residuals, processes), 1):
        print(f"{i:>2}  {n:<22} {e:>10.2f} {e**2:>8.4f}  {p}")
    print("-" * 68)
    print(f"    {'Sum of squares':<22} {'':>10} {sum_sq:>8.4f}")
    print(f"    {'RSS  (Eq. 5)':<22} {e_rss:>10.4f} mm")
    print(f"    {'Linear sum':<22} {lin:>10.4f} mm")
    print(f"    {'Requirement':<22} {REQUIREMENT_MM:>10.2f} mm")
    print()

    print("=" * 68)
    print("SENSITIVITY AND VARIANCE SHARE  (Eq. 6 + 7)")
    print("=" * 68)
    print(f"  {'Category':<22} {'S_i':>7}  {'Var share':>10}  Process")
    for n, e, p in zip(names, residuals, processes):
        s = sensitivity(e, e_rss)
        v = variance_share(e, residuals)
        print(f"  {n:<22} {s:>7.3f}  {v:>9.1%}  {p}")

    print()
    margin = REQUIREMENT_MM - e_rss
    verdict = "PASS" if e_rss < REQUIREMENT_MM else "FAIL"
    print("=" * 68)
    print(f"  RSS = {e_rss:.4f} mm   Requirement = {REQUIREMENT_MM:.1f} mm   "
          f"Margin = {margin:.4f} mm   [{verdict}]")
    print("=" * 68)


def main():
    print_table1()
    print_table2()


if __name__ == "__main__":
    main()
