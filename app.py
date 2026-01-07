import streamlit as st
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# ----------------------------
# Page configuration
# ----------------------------
st.set_page_config(page_title="Euler–Bernoulli Beam (Macaulay)", layout="wide")

st.title("Euler–Bernoulli Beam Analysis")
st.subheader("Using Singularity (Macaulay) Function")

# ----------------------------
# User Inputs
# ----------------------------
st.sidebar.header("Beam Parameters")

L = st.sidebar.number_input("Beam Length L (m)", value=10.0, min_value=0.1)
E = st.sidebar.number_input("Young's Modulus E (Pa)", value=200e9, format="%.2e")
I = st.sidebar.number_input("Moment of Inertia I (m^4)", value=8e-6, format="%.2e")

support_type = st.sidebar.selectbox(
    "Support Type",
    ["Simply Supported", "Cantilever", "Fixed-Fixed"]
)

st.sidebar.header("Loads")

P = st.sidebar.number_input("Point Load P (N)", value=10000.0)
a = st.sidebar.number_input("Point Load Position a (m)", value=L/2, min_value=0.0, max_value=L)

w = st.sidebar.number_input("UDL w (N/m)", value=2000.0)

# ----------------------------
# Symbolic Definitions
# ----------------------------
x = sp.symbols('x', real=True)
H = sp.Heaviside

# ----------------------------
# Reactions based on support type
# ----------------------------
if support_type == "Simply Supported":
    R1 = P*(L-a)/L + w*L/2
    R2 = P*a/L + w*L/2

    M_expr = (
        R1*x
        - P*(x-a)*H(x-a)
        - w*x**2/2
    )

elif support_type == "Cantilever":
    R1 = P + w*L
    M0 = P*a + w*L**2/2

    M_expr = (
        -M0
        + R1*x
        - P*(x-a)*H(x-a)
        - w*x**2/2
    )

elif support_type == "Fixed-Fixed":
    R1 = P*(L-a)/L + w*L/2
    M0 = -(P*a*(L-a)/L + w*L**2/12)

    M_expr = (
        M0
        + R1*x
        - P*(x-a)*H(x-a)
        - w*x**2/2
    )

# ----------------------------
# Beam Equations
# ----------------------------
V_expr = sp.diff(M_expr, x)
theta_expr = sp.integrate(M_expr/(E*I), x)
y_expr = sp.integrate(theta_expr, x)

# ----------------------------
# Numerical Evaluation
# ----------------------------
x_vals = np.linspace(0, L, 500)

M_func = sp.lambdify(x, M_expr, "numpy")
V_func = sp.lambdify(x, V_expr, "numpy")
theta_func = sp.lambdify(x, theta_expr, "numpy")
y_func = sp.lambdify(x, y_expr, "numpy")

M_vals = M_func(x_vals)
V_vals = V_func(x_vals)
theta_vals = theta_func(x_vals)
y_vals = y_func(x_vals)

# ----------------------------
# Plotting
# ----------------------------
fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

axs[0].plot(x_vals, V_vals, color="blue")
axs[0].set_ylabel("Shear Force V (N)")
axs[0].grid()

axs[1].plot(x_vals, M_vals, color="red")
axs[1].set_ylabel("Bending Moment M (N·m)")
axs[1].grid()

axs[2].plot(x_vals, theta_vals, color="green")
axs[2].set_ylabel("Slope θ (rad)")
axs[2].grid()

axs[3].plot(x_vals, y_vals, color="purple")
axs[3].set_ylabel("Deflection y (m)")
axs[3].set_xlabel("x (m)")
axs[3].grid()

st.pyplot(fig)

# ----------------------------
# Numerical Results
# ----------------------------
st.subheader("Numerical Results")

st.write(f"Maximum Shear Force: {np.max(np.abs(V_vals)):.3e} N")
st.write(f"Maximum Bending Moment: {np.max(np.abs(M_vals)):.3e} N·m")
st.write(f"Maximum Slope: {np.max(np.abs(theta_vals)):.3e} rad")
st.write(f"Maximum Deflection: {np.max(np.abs(y_vals)):.3e} m")
