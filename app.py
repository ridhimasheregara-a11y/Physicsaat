import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftshift, fftfreq

# 1. High-Contrast Custom CSS for Neon Purple Highlights & Maximum Text Visibility
custom_css = """
body, .gradio-container {
    background-color: #0b0f19 !important;
}
h1, h2, h3, p, span, label, .block-title {
    color: #ffffff !important;         /* Forces all text to be crisp, solid white */
    font-weight: bold !important;
}
.gr-form, .block {
    background-color: #111827 !important; /* Secondary card background */
    border: 2px solid #bc00dd !important;  /* Sharp neon purple panel borders */
}
input, select, .dropdown {
    background-color: #1f2937 !important;
    color: #ffffff !important;
    border: 1px solid #bc00dd !important;
}
/* Stretches the diagram display module to make it larger */
.type-plot {
    min-height: 550px !important;
}
"""

OBJECT_PRESETS = {
    "🔬 Electron (Quantum Baseline)": 1.0,
    "⚛️ Alpha Particle (Heavier)": 7300.0,
    "🦠 Virus / Large Molecule": 500000.0,
    "🌪️ Speck of Dust (Macro Scale)": 1e12,
    "⚽ Football / Ball (Classical Scale)": 1e25
}

def web_simulation(sigma_x, object_type, manual_mass):
    if object_type == "✏️ Custom Mass (Use Slider Below)":
        mass = manual_mass
    else:
        mass = OBJECT_PRESETS[object_type]

    # 2. Physics Backend Computation
    N = 2000                     
    dx = 0.05                    
    x = np.linspace(-N*dx/2, N*dx/2, N, endpoint=False)

    psi_x = (1.0 / (sigma_x * np.sqrt(2 * np.pi))) * np.exp(-x**2 / (2 * sigma_x**2))
    probability_x = np.abs(psi_x)**2
    probability_x /= np.sum(probability_x) * dx
    delta_x = np.sqrt(np.sum((x - np.sum(x * probability_x) * dx)**2 * probability_x) * dx)

    psi_p = fftshift(fft(psi_x))
    p_wave = fftshift(fftfreq(N, d=dx)) * 2 * np.pi 
    p = p_wave * mass
    
    probability_p = np.abs(psi_p)**2
    dp = p[1] - p[0]
    probability_p /= np.sum(probability_p) * dp
    delta_p = np.sqrt(np.sum((p - np.sum(p * probability_p) * dp)**2 * probability_p) * dp)

    uncertainty_product = delta_x * delta_p

    # 3. Enlarged Graphs Engine - Expanded canvas resolution via figsize=(15, 6)
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor='#0b0f19')
    
    ax1.set_facecolor('#111827')
    ax2.set_facecolor('#111827')

    # Position Graph - Bright Cyber Neon Cyan
    ax1.plot(x, probability_x, color='#00f2fe', lw=3.5)
    ax1.fill_between(x, probability_x, color='#00f2fe', alpha=0.20)
    ax1.set_title("Position Space (Particle Location Probability)", fontsize=13, fontweight='bold', color='#00f2fe')
    ax1.set_xlim(-8, 8)
    ax1.set_xlabel("Position (x)", fontsize=11, color='#ffffff')
    ax1.set_ylabel("Probability Density", fontsize=11, color='#ffffff')
    ax1.grid(True, linestyle='--', color='#374151', alpha=0.6)
    ax1.tick_params(colors='white', labelsize=10)

    # Momentum Graph - Bright Cyber Neon Magenta/Pink
    ax2.plot(p_wave, probability_p, color='#ff007f', lw=3.5)
    ax2.fill_between(p_wave, probability_p, color='#ff007f', alpha=0.20)
    ax2.set_title("Momentum Space (Frequency Spectrum)", fontsize=13, fontweight='bold', color='#ff007f')
    ax2.set_xlim(-8, 8)
    ax2.set_xlabel("Momentum (p)", fontsize=11, color='#ffffff')
    ax2.set_ylabel("Probability Density", fontsize=11, color='#ffffff')
    ax2.grid(True, linestyle='--', color='#374151', alpha=0.6)
    ax2.tick_params(colors='white', labelsize=10)

    scale_note = ""
    if mass > 10000:
        scale_note = "\n\n⚠️ **Classical Scale Observation:** Because the mass is so large, the velocity/momentum uncertainties flatten out infinitely relative to human measurements, showing why baseballs don't appear blurry or display quantum wave behaviors in real life!"

    summary_text = (
        f"⚡ **QUANTUM METRIC ANALYZER**\n\n"
        f"• Object Profile: **{object_type}**\n"
        f"• Relative Mass factor ($m$): **{mass:,.1f}**\n"
        f"• Position Uncertainty ($\Delta x$): **{delta_x:.3f}**\n"
        f"• Momentum Uncertainty ($\Delta p$): **{delta_p:.3f}**\n"
        f"• Uncertainty Product ($\Delta x \\cdot \Delta p$): **{uncertainty_product:.3f}** *(Theoretical Minimum = 0.500)*"
        f"{scale_note}"
    )
    
    plt.tight_layout()
    return fig, summary_text

def toggle_mass_slider(choice):
    if choice == "✏️ Custom Mass (Use Slider Below)":
        return gr.update(visible=True)
    return gr.update(visible=False)

# 4. Create App Frame with Stable Base Theme + Injecting the Custom CSS overrides
with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="Cyberpunk Quantum Simulator") as demo:
    gr.Markdown("# 🔮 Neon Heisenberg Uncertainty Simulator")
    gr.Markdown("Interactive workspace modeling spatial compression against frequency shifting fields across classical and particle scales.")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🎛️ SYSTEM CONTROLS")
            
            obj_input = gr.Dropdown(
                choices=list(OBJECT_PRESETS.keys()) + ["✏️ Custom Mass (Use Slider Below)"],
                value="🔬 Electron (Quantum Baseline)",
                label="Target Entity Profile Preset"
            )
            
            slider_width = gr.Slider(minimum=0.2, maximum=4.0, value=1.0, step=0.1, label="Wave Packet Boundary (σ_x)")
            slider_mass = gr.Slider(minimum=1.0, maximum=100.0, value=1.0, step=0.5, label="Custom Mass Engine Calibration", visible=False)
            
            output_text = gr.Markdown()
            
        with gr.Column(scale=2):
            output_plot = gr.Plot(label="Quantum Distribution Render")
            
    obj_input.change(fn=toggle_mass_slider, inputs=obj_input, outputs=slider_mass)
    
    input_dependencies = [slider_width, obj_input, slider_mass]
    slider_width.change(fn=web_simulation, inputs=input_dependencies, outputs=[output_plot, output_text])
    obj_input.change(fn=web_simulation, inputs=input_dependencies, outputs=[output_plot, output_text])
    slider_mass.change(fn=web_simulation, inputs=input_dependencies, outputs=[output_plot, output_text])
    demo.load(fn=web_simulation, inputs=input_dependencies, outputs=[output_plot, output_text])
import os
demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))



