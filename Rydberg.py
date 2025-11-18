#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 09:05:31 2025

@author: helenantrobus
"""

# %%


import pandas as pd
import numpy as np
from matplotlib import pyplot as plt

# %%


# reading in data

df_red = pd.read_csv("Data/Rydberg(Red).csv", usecols=[3, 4], header=0)

m_red = df_red["maxima"]
angle_red = df_red["angle from central maximum.1"]

mask_red = np.isnan(angle_red)
mask_red = ~mask_red

m_red = m_red[mask_red]
angle_red = angle_red[mask_red]
sin_angle_red = np.abs(np.sin(np.deg2rad(angle_red)))

m_red = m_red.to_numpy()
sin_angle_red = sin_angle_red.to_numpy()
m_err = np.zeros(m_red.shape)
angle_err = np.deg2rad(5/60)
sin_angle_red_err = np.abs(np.cos(np.deg2rad(angle_red))) * angle_err

fit_red, cov_red = np.polyfit(m_red, sin_angle_red, 1, w=1/sin_angle_red_err, cov="unscaled")
slope_red_err = np.sqrt(cov_red[0, 0])
int_red_err = np.sqrt(cov_red[1, 1])
fitted_line_red = np.polyval(fit_red, m_red)

plt.grid()
plt.xlabel("Order m")
plt.ylabel("Sin(theta)")
plt.errorbar(m_red, sin_angle_red, yerr = sin_angle_red_err, ls="none", fmt="x")
plt.plot(m_red, fitted_line_red)
plt.savefig("Output/red.png", dpi=500)
plt.show()

# %%


df_cyan = pd.read_csv("Data/Rydberg(Cyan).csv", usecols=[1, 2], header=0)

m_cyan = df_cyan["Order of maximum"]
angle_cyan = df_cyan["Angle from central maximum"]

mask_cyan = np.isnan(angle_cyan)
mask_cyan = ~mask_cyan

m_cyan = m_cyan[mask_cyan]
angle_cyan = angle_cyan[mask_cyan]
sin_angle_cyan = np.abs(np.sin(np.deg2rad(angle_cyan)))

m_cyan = m_cyan.to_numpy()
sin_angle_cyan = sin_angle_cyan.to_numpy()
m_cyan_err = np.zeros(m_cyan.shape)
angle_cyan_err = np.deg2rad(5/60)
sin_angle_cyan_err = np.abs(np.cos(np.deg2rad(angle_cyan))) * angle_cyan_err

fit_cyan, cov_cyan = np.polyfit(m_cyan, sin_angle_cyan, 1, w=1/sin_angle_cyan_err, cov="unscaled")
slope_cyan_err = np.sqrt(cov_cyan[0, 0])
int_cyan_err = np.sqrt(cov_cyan[1, 1])
fitted_line_cyan = np.polyval(fit_cyan, m_cyan)

plt.grid()
plt.xlabel("Order m")
plt.ylabel("Sin(theta)")
plt.errorbar(m_cyan, sin_angle_cyan, yerr = sin_angle_cyan_err, ls="none", fmt="x")
plt.plot(m_cyan, fitted_line_cyan)
plt.savefig("Output/cyan", dpi = 500)
plt.show()

# %%


df_violet = pd.read_csv("Data/Rydberg(Violet).csv", usecols=[1, 2], nrows=4, header=0)

m_violet = df_violet["Order of maximum"]
angle_violet = df_violet["Angle from central maximum"]

mask_violet = np.isnan(angle_violet)
mask_violet = ~mask_violet

m_violet = m_violet[mask_violet]
angle_violet = angle_violet[mask_violet]
sin_angle_violet = np.abs(np.sin(np.deg2rad(angle_violet)))

m_violet = m_violet.to_numpy()
sin_angle_violet = sin_angle_violet.to_numpy()
m_violet_err = np.zeros(m_violet.shape)
angle_violet_err = np.deg2rad(5/60)
sin_angle_violet_err = np.abs(np.cos(np.deg2rad(angle_violet))) * angle_violet_err

fit_violet, cov_violet = np.polyfit(m_violet, sin_angle_violet, 1, w=1/sin_angle_violet_err, cov="unscaled")
slope_violet_err = np.sqrt(cov_violet[0, 0])
int_violet_err = np.sqrt(cov_violet[1, 1])
fitted_line_violet = np.polyval(fit_violet, m_violet)

plt.grid()
plt.xlabel("Order m")
plt.ylabel("Sin(theta)")
plt.errorbar(m_violet, sin_angle_violet, yerr = sin_angle_violet_err, ls="none", fmt="x")
plt.plot(m_violet, fitted_line_violet)
plt.savefig("Output/violet", dpi=500)
plt.show()

# %%


x_red = (1/9-1/4)
x_cyan = (1/16-1/4)
x_violet = (1/25-1/4)

spacing = 1/8e4

wavelength_red = fit_red[0] * spacing
wavelength_cyan = fit_cyan[0] * spacing
wavelength_violet = fit_violet[0] * spacing

x = np.array([x_red, x_cyan, x_violet])
wavelength = np.array([wavelength_red, wavelength_cyan, wavelength_violet])
wavelength_inv = 1/wavelength
wavelength_err = np.array([slope_red_err, slope_cyan_err, slope_violet_err]) * spacing

wavelength_inv_err = wavelength_err / wavelength**2

fit_R, cov_R = np.polyfit(x, wavelength_inv, 1, w=1/wavelength_inv_err, cov="True")
R_err = np.sqrt(cov_R[0, 0])
fitted_line_R = np.polyval(fit_R, x)

plt.grid()
plt.xlabel("1/n^2 - 1/p^2")
plt.ylabel("1/lambda")
plt.errorbar(x, wavelength_inv, yerr=wavelength_inv_err, fmt="x", ls="none")
plt.plot(x, fitted_line_R)
plt.savefig("Output/final", dpi=500)
plt.show()
# %%

print(f"The value of the Rydberg constant is {-1*fit_R[0]} +- {R_err} m^-1")
print(f"This is within {np.abs((-1*fit_R[0]-10973731.6)/10973731.6) * 100} % of the real value") 