from flask import Flask, render_template, request
import numpy as np

app = Flask(__name__)

# Reduced Planck's constant (J·s)
HBAR = 1.054571817e-34

# Reference masses in kg
OBJECT_PRESETS = {
    "electron": ("Electron", 9.1093837e-31),
    "proton": ("Proton", 1.6726219e-27),
    "hydrogen_atom": ("Hydrogen Atom", 1.6735575e-27),
    "c60": ("C₆₀ Buckyball", 1.196e-24),
    "virus": ("Virus", 1.0e-18),
    "dust": ("Dust Speck", 1.0e-12),
    "baseball": ("Baseball", 0.145),
    "custom": ("Custom Object", None),
}

# Baseline velocity uncertainty used to lock the axis frame for any chosen mass
REF_DELTA_V = 1000.0


def calculate_heisenberg(object_key: str, custom_mass: float | None, delta_v: float) -> dict:
    label, preset_mass = OBJECT_PRESETS.get(object_key, ("Custom Object", None))
    mass = custom_mass if object_key == "custom" else preset_mass

    if mass is None or mass <= 0:
        raise ValueError("Mass must be greater than 0 kg.")
    if delta_v <= 0:
        raise ValueError("Velocity uncertainty (Δv) must be greater than 0 m/s.")

    # Core Heisenberg Inequality: Δx * Δp >= ħ / 2
    delta_p = mass * delta_v
    min_delta_x = HBAR / (2.0 * delta_p)
    heisenberg_limit = HBAR / 2.0

    # Natural scale for this mass (locked across all Δv changes so axes stay constant)
    ref_delta_p = mass * REF_DELTA_V
    ref_delta_x = HBAR / (2.0 * ref_delta_p)

    # Asymmetric canonical windows: Position appears broad while Momentum appears sharp at baseline
    x_span = 3.0 * ref_delta_x
    p_span = 6.0 * ref_delta_p

    # Odd number of points (241) guarantees exact x = 0 and p = 0 are always sampled (never y = 0!)
    x_vals = np.linspace(-x_span, x_span, 241)
    p_vals = np.linspace(-p_span, p_span, 241)

    # Area-conserving normalized Gaussian probability densities:
    # |ψ(x)|² = (1 / (Δx √2π)) exp(-x² / (2 Δx²))
    # |φ(p)|² = Fourier dual of ψ(x) = (1 / (Δp √2π)) exp(-p² / (2 Δp²))
    ref_pos_peak = 1.0 / (ref_delta_x * np.sqrt(2.0 * np.pi))
    ref_mom_peak = 1.0 / (ref_delta_p * np.sqrt(2.0 * np.pi))

    pos_density = ((1.0 / (min_delta_x * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * (x_vals / min_delta_x) ** 2
    )) / ref_pos_peak

    mom_density = ((1.0 / (delta_p * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * (p_vals / delta_p) ** 2
    )) / ref_mom_peak

    # Scale classification
    if min_delta_x >= 1e-3:
        scale_note = "Macroscopic (millimeter+ — directly observable)"
    elif min_delta_x >= 1e-9:
        scale_note = "Nanoscale (atomic & molecular dimensions)"
    elif min_delta_x >= 1e-15:
        scale_note = "Subatomic (nuclear dimensions)"
    else:
        scale_note = "Sub-nuclear (classical behavior, negligible uncertainty)"

    return {
        "object_key": object_key,
        "object_label": label,
        "mass_kg": mass,
        "delta_v": delta_v,
        "delta_p": delta_p,
        "min_delta_x": min_delta_x,
        "heisenberg_limit": heisenberg_limit,
        "regime": "Quantum Regime" if min_delta_x > 1e-12 else "Classical Limit",
        "scale_note": scale_note,
        "x_labels": [f"{x:.2e}" for x in x_vals],
        "pos_pdf": [round(float(min(y, 2.5)), 4) for y in pos_density],
        "p_labels": [f"{p:.2e}" for p in p_vals],
        "mom_pdf": [round(float(min(y, 2.5)), 4) for y in mom_density],
    }


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    object_key = "electron"
    custom_mass = 9.1093837e-31
    delta_v = 1000.0

    if request.method == "POST":
        object_key = request.form.get("object_type", "electron")
        try:
            delta_v = float(request.form.get("delta_v", 1000.0))
            raw_mass = request.form.get("mass_kg", "")
            custom_mass = float(raw_mass) if raw_mass else None
        except ValueError:
            error = "Please enter valid numeric values (scientific notation like 1e-20 is supported)."

    try:
        result = calculate_heisenberg(object_key, custom_mass, delta_v)
    except ValueError as e:
        error = str(e)
        result = calculate_heisenberg("electron", None, 1000.0)

    return render_template(
        "index.html",
        presets=OBJECT_PRESETS,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)