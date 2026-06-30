# =====================================================================
# paper_calculations.py
# ---------------------------------------------------------------------
# Reproduces every numerical calculation in the paper:
#   "Applying Model-Based Cyber-Physical Systems Engineering
#    to Humanoid Calibration" (MFOCALS, SMC 2026, submission 945).
#
# WHAT THIS SCRIPT IS
#   A standalone, self-checking calculator. It recomputes the numbers
#   that appear in the paper's equations and tables, then compares its
#   own results to the values printed in the paper and prints PASS/FAIL.
#
# HOW TO RUN IT
#   You need only Python 3 (any recent version). No packages to install.
#   From a terminal:           python paper_calculations.py
#   Or in VS Code:             press the Run button.
#
# WHY "import math" IS THE ONLY IMPORT
#   "math" ships with Python itself. We use it for the square root
#   function math.sqrt(). Nothing else is required, so the file is
#   fully standalone and will run on any machine with Python.
# =====================================================================

import math  # gives us math.sqrt() for the Root-Sum-Square formulas


# =====================================================================
# SECTION 1 - The equations from the paper, written as Python functions
# ---------------------------------------------------------------------
# A "function" is a named, reusable block of math. You give it inputs
# (the values in the parentheses) and it "return"s an output. Defining
# each equation once here keeps the logic in one place and lets the
# report at the bottom call them with real numbers.
# =====================================================================


def tcp_from_angle(L_mm, dtheta_rad):
    """
    Eq. (1) in the paper:  delta_p  ~=  L * delta_theta

    Meaning: a small ANGLE error at a joint (delta_theta) shows up as a
    POSITION error at the tool center point (the robot's "fingertip").
    The further the joint is from the tip (the lever arm L), the bigger
    that position error becomes.

    Inputs:
        L_mm        lever-arm distance from the joint to the tip, in mm
        dtheta_rad  the angular error, in RADIANS (not degrees)
    Returns:
        the position error at the tip, in mm
    """
    return L_mm * dtheta_rad  # straight multiplication, exactly as Eq. 1


def dp_total(dp_sh, dp_el, dp_wr):
    """
    Eq. (2) in the paper:
        delta_p_total = sqrt( 3*dp_sh^2  +  dp_el^2  +  3*dp_wr^2 )

    Meaning: combine the position errors from the three joint groups of
    the 7-DOF arm into one number. The arm has:
        shoulder = 3 joints  -> the factor 3 in front of dp_sh^2
        elbow    = 1 joint   -> no factor (just dp_el^2)
        wrist    = 3 joints  -> the factor 3 in front of dp_wr^2
    The "**2" means "squared", and math.sqrt() takes the square root.

    NOTE: the paper never plugs numbers into this equation, so we cannot
    check it against a printed value. It is included as a working tool.
    """
    return math.sqrt(3 * dp_sh**2 + dp_el**2 + 3 * dp_wr**2)


def e_dh(e_link, e_axis_misalign, e_axis_offset):
    """
    Eq. (3) in the paper:
        e_DH = sqrt( e_link^2 + e_axis_misalign^2 + e_axis_offset^2 )

    Meaning: the three geometric (Denavit-Hartenberg) error sources
    from the limb level are combined into ONE "DH kinematic" residual
    using Root-Sum-Square.

    NOTE: in the paper the final DH value (1.50 mm) is ASSIGNED by
    engineering judgment, not computed from specific inputs here. This
    function is provided so the formula is available if you later supply
    the three component values.
    """
    return math.sqrt(e_link**2 + e_axis_misalign**2 + e_axis_offset**2)


def rss(residuals):
    """
    Eq. (4) / Eq. (5) in the paper:  e_RSS = sqrt( sum of e_i^2 )

    Root-Sum-Square (RSS) is the standard way to combine independent
    error sources. You square each one, add the squares, take the root.

    Input:
        residuals  a LIST of residual values, e.g. [0.48, 0.03, ...]
    Returns:
        the single combined RSS value
    """
    # "e**2 for e in residuals" squares every item in the list.
    # sum(...) adds them up. math.sqrt(...) takes the root.
    return math.sqrt(sum(e**2 for e in residuals))


def linear_sum(residuals):
    """
    The "worst-case linear sum" the paper reports next to the RSS.
    It simply adds the residuals with no squaring. It is always larger
    than (or equal to) the RSS, which is why RSS is less conservative.
    """
    return sum(residuals)


def sensitivity(e_i, e_rss):
    """
    Eq. (6) in the paper:  S_i = e_i / e_RSS

    Meaning: how strongly the total error responds to a change in one
    category. A category with a big residual relative to the total has
    a high sensitivity, so improving it gives the most benefit.
    """
    return e_i / e_rss


def variance_share(e_i, residuals):
    """
    Eq. (7) in the paper:  share = e_i^2 / sum(e_j^2)

    Meaning: what FRACTION of the total VARIANCE (the sum of squares)
    comes from one category. The paper reports the DH category at ~0.80,
    i.e. about 80 percent of the total variance.
    """
    return e_i**2 / sum(e**2 for e in residuals)


# =====================================================================
# SECTION 1b - Arm geometry and Table I (TCP-impact) calculations
# ---------------------------------------------------------------------
# These constants and functions evaluate Eq. (1) and Eq. (2) with the
# lever-arm distances for the paper's representative 7-DoF arm. They
# reproduce the "TCP (mm)" column of Table I for the rows whose error
# magnitudes are given as angles.
#
# Lever arms (joint-group centre to end-effector):
#   shoulder = 790 mm  (3 joints)
#   elbow    = 460 mm  (1 joint)
#   wrist    = 190 mm  (3 joints)
# =====================================================================

L_SHOULDER_MM = 790.0   # shoulder group (3 joints) to TCP
L_ELBOW_MM    = 460.0   # elbow joint   (1 joint)  to TCP
L_WRIST_MM    = 190.0   # wrist group   (3 joints) to TCP


def deg_to_rad(degrees):
    return degrees * math.pi / 180.0


def arcmin_to_rad(arcmin):
    return deg_to_rad(arcmin / 60.0)


def arcsec_to_rad(arcsec):
    return deg_to_rad(arcsec / 3600.0)


def tcp_aggregated(dtheta_rad):
    """
    Eq. (2) evaluated with the paper's arm geometry.

    Each joint group contributes  dp = L * dtheta  per joint, and the
    groups are RSS-combined across all 7 joints:
        delta_p_total = sqrt( 3*dp_sh^2 + dp_el^2 + 3*dp_wr^2 )
    """
    dp_sh = L_SHOULDER_MM * dtheta_rad
    dp_el = L_ELBOW_MM    * dtheta_rad
    dp_wr = L_WRIST_MM    * dtheta_rad
    return math.sqrt(3*dp_sh**2 + dp_el**2 + 3*dp_wr**2)


# Table I rows for sources whose magnitude is given as an angle.
# Each row: (label, computed_tcp_mm, paper_tcp_mm, process_code, note)
# computed_tcp_mm is None where the error is not angle-based.
#
# M2 (electrical angle misalignment ±0.01 rad) is at the motor shaft;
# dividing by the implied gear ratio ~115 gives ~0.005 deg at the
# joint output, which produces 0.13 mm at the TCP.
#
# M5 (cogging ripple, <5 % rated torque) requires motor torque and
# joint stiffness to convert to an angle, so it is not reproduced here.
TABLE_I_ROWS = [
    # --- Motor level (×7 joints) ---
    ("Comm. encoder eccentricity",   tcp_aggregated(deg_to_rad(0.01)),    0.26, "M1", "0.01 deg angular equiv"),
    ("Electrical angle misalign.",   tcp_aggregated(deg_to_rad(0.005)),   0.13, "M2", "0.01 rad / gear ~115 => 0.005 deg equiv"),
    ("Cogging ripple",               None,                                0.03, "M5", "torque-based, not angle-derivable"),
    # --- Geared motor / joint level (×7 joints) ---
    ("Output encoder eccentricity",  tcp_aggregated(deg_to_rad(0.01)),    0.26, "G1", "0.01 deg angular equiv"),
    ("Encoder zero offset",          tcp_aggregated(deg_to_rad(0.01)),    0.26, "G3", "0.01 deg angular equiv"),
    ("Backlash (0.5 arcmin)",        tcp_aggregated(arcmin_to_rad(0.5)),  0.22, "G4", "lower bound"),
    ("Backlash (1.5 arcmin)",        tcp_aggregated(arcmin_to_rad(1.5)),  0.65, "G4", "upper bound"),
    ('Transmission error (10")',     tcp_aggregated(arcsec_to_rad(10.0)), 0.07, "G5", "lower bound"),
    ('Transmission error (30")',     tcp_aggregated(arcsec_to_rad(30.0)), 0.22, "G5", "upper bound"),
]


# =====================================================================
# SECTION 2 - The data from Table II of the paper
# ---------------------------------------------------------------------
# Table II lists the SEVEN consolidated error categories. These seven
# residual values are the inputs that drive the entire RSS analysis
# (the RSS total, the linear sum, the sensitivities, the variance share).
#
# Each row below is a "tuple" of three items:
#     ( category name , residual in mm , which calibration steps it covers )
# CATEGORIES is a "list" holding all seven tuples.
# =====================================================================

CATEGORIES = [
    # name                      residual(mm)   governing process steps
    ("Encoder sensing",          0.48,         "M1, M2, G1, G3"),
    ("Cogging ripple",           0.03,         "M5"),
    ("Backlash",                 0.22,         "G4"),
    ("Transmission error",       0.06,         "G5"),
    ("Structural deflection",    0.50,         "G6, L6, L8"),
    ("DH kinematic",             1.50,         "L3"),
    ("Assembly offset",          0.20,         "S2"),
]


# =====================================================================
# SECTION 3 - Build the report and self-check against the paper
# ---------------------------------------------------------------------
# report_table1() prints the Table I TCP calculations and verifies them.
# report()        prints Table II and verifies the RSS budget.
# =====================================================================

def report_table1():
    tol = 0.01   # mm tolerance when comparing to rounded paper values
    print("=" * 72)
    print("TABLE I  -  TCP impact per error source (angle-based rows, Eq. 1+2)")
    print(f"  Lever arms: shoulder={L_SHOULDER_MM:.0f} mm  "
          f"elbow={L_ELBOW_MM:.0f} mm  wrist={L_WRIST_MM:.0f} mm")
    print("=" * 72)
    print(f"{'Source':<30} {'Computed':>9} {'Paper':>6}   Check  Process")
    print("-" * 72)

    all_ok = True
    for label, computed, paper_val, process, note in TABLE_I_ROWS:
        if computed is None:
            print(f"  {label:<28} {'N/A':>9} {paper_val:>6.2f}   N/A    {process}  ({note})")
            continue
        ok   = abs(computed - paper_val) <= tol
        all_ok = all_ok and ok
        mark = "OK " if ok else "XX "
        suffix = f"  ({note})" if note else ""
        print(f"  {label:<28} {computed:>9.4f} {paper_val:>6.2f}   {mark}   {process}{suffix}")

    print()
    if all_ok:
        print("All angle-based Table I rows match paper values (tol = 0.01 mm).")
    else:
        print("MISMATCH in one or more Table I rows - check XX lines above.")
    print()


def report():
    report_table1()

    # Pull the three columns out of CATEGORIES into separate lists.
    names     = [row[0] for row in CATEGORIES]  # the category names
    residuals = [row[1] for row in CATEGORIES]  # the residual numbers
    processes = [row[2] for row in CATEGORIES]  # the process-step labels

    # ----- print Table II exactly as it appears in the paper -----
    print("=" * 68)
    print("TABLE II  -  Consolidated error budget")
    print("=" * 68)
    # The f"..." strings let us insert values; the :>9.4f etc. control
    # width and decimal places so the columns line up neatly.
    print(f"{'#':>2}  {'Category':<22} {'Resid(mm)':>9} {'Resid^2':>9}  Process")
    for i, (n, e, p) in enumerate(zip(names, residuals, processes), start=1):
        print(f"{i:>2}  {n:<22} {e:>9.2f} {e**2:>9.4f}  {p}")

    # ----- the three headline aggregate numbers -----
    sum_sq = sum(e**2 for e in residuals)  # sum of squares (paper: 2.8233)
    e_rss  = rss(residuals)                # RSS total      (paper: 1.68)
    lin    = linear_sum(residuals)         # linear sum     (paper: 2.99)

    print("-" * 68)
    print(f"    {'Sum of squares':<22} {'':>9} {sum_sq:>9.4f}")
    print(f"    {'RSS = sqrt(sum)':<22} {e_rss:>9.2f}")
    print(f"    {'Linear sum':<22} {lin:>9.2f}")
    print(f"    {'5 mm limit':<22} {5.00:>9.2f}")

    # ----- verify every computed value against the paper -----
    print()
    print("=" * 68)
    print("VERIFICATION against the values printed in the paper")
    print("=" * 68)

    # Each check is: (label, value we computed, value in paper, tolerance).
    # "tolerance" is how far apart they may be and still count as equal,
    # because the paper rounds its printed numbers.
    checks = [
        ("Sum of squares (paper: 2.8233)", sum_sq, 2.8233, 1e-4),
        ("RSS total      (paper: 1.68)",   e_rss,  1.68,   5e-3),
        ("Linear sum     (paper: 2.99)",   lin,    2.99,   5e-3),
        # Eq. (7): DH variance share, paper says about 0.80
        ("DH variance share (paper: 0.80)", variance_share(1.50, residuals), 0.80, 5e-3),
        # Eq. (6): the three sensitivities the paper names explicitly
        ("S_DH      (paper: 0.89)", sensitivity(1.50, e_rss), 0.89, 5e-3),
        ("S_struct  (paper: 0.30)", sensitivity(0.50, e_rss), 0.30, 5e-3),
        ("S_encoder (paper: 0.29)", sensitivity(0.48, e_rss), 0.29, 5e-3),
    ]

    all_ok = True  # becomes False if any single check fails
    for label, got, want, tol in checks:
        ok = abs(got - want) <= tol     # are computed and paper within tolerance?
        all_ok = all_ok and ok          # remember if anything failed
        mark = "OK " if ok else "XX "   # tag the line so failures stand out
        print(f"[{mark}] {label:<34} computed = {got:.4f}")

    # ----- list the sensitivity of every category (Eq. 6) -----
    print()
    print("All sensitivities  S_i = e_i / e_RSS   (Eq. 6):")
    for n, e in zip(names, residuals):
        print(f"    S({n:<22}) = {sensitivity(e, e_rss):.3f}")

    print()
    print("RESULT:", "all paper values reproduced."
          if all_ok else "MISMATCH - check the XX lines above.")


# =====================================================================
# SECTION 4 - Run the report when the file is executed directly
# ---------------------------------------------------------------------
# This standard Python line means: "if someone runs this file, call
# report()." If the file were instead imported by another script, this
# block would NOT run, which is the conventional, safe behavior.
# =====================================================================

if __name__ == "__main__":
    report()
