# -*- coding: utf-8 -*-
"""
Created on Tue Dec 29 15:07:49 2026

@author: juan_munoz
"""

import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Pronóstico Demanda 2026", layout="wide")
st.title(" Pronóstico de Demanda 2026")

# ---------- 1. CARGA DE DATOS (cacheada) ----------
@st.cache_data
def cargar_excel(archivo):
    return pd.read_excel(archivo, header=None)

archivo = st.file_uploader("demanda_23_25.xlsx", type=["xlsx"])
if not archivo:
    st.info("Sube el archivo para comenzar")
    st.stop()

df_demanda = cargar_excel(archivo)

# ---------- 2. DETECCIÓN DE ESTRUCTURA (función pura) ----------
def detectar_estructura(df):
    fila_anos = next(
        (i for i in range(min(10, len(df)))
         for j in range(min(10, len(df.columns)))
         if str(df.iloc[i, j]) == '2023'),
        None
    )
    fila_enc = next(
        (i for i in range(min(10, len(df)))
         if 'Estado' in str(df.iloc[i, 0]) or 'Poblacion' in str(df.iloc[i, 0])),
        None
    )
    return fila_anos, fila_enc

fila_anos, fila_enc = detectar_estructura(df_demanda)
st.write(f" Años en fila {fila_anos}, encabezados en fila {fila_enc}")

# ---------- 3. AGRUPAR CIUDADES (vectorizado, cacheado) ----------
def _limpiar_valor(v):
    if pd.isna(v): return 0.0
    if isinstance(v, str):
        v = v.replace(',', '').replace(' ', '').replace('$', '').strip()
        try: v = float(v)
        except: return 0.0
    return float(v) if v > 0 else 0.0
    
@st.cache_data
def agrupar_ciudades(df, fila_anos, fila_enc):
    columnas_por_ano = {2023: [], 2024: [], 2025: []}
    for j in range(len(df.columns)):
        val = df.iloc[fila_anos, j]
        if val in (2023, 2024, 2025):
            columnas_por_ano[int(val)].append(j)

    inicio = (fila_enc or 0) + 1
    datos_por_ciudad = {}
    for idx in range(inicio, len(df)):
        ciudad = df.iloc[idx, 2]
        estado = df.iloc[idx, 1]
        if pd.isna(ciudad) or str(ciudad).strip() in ("", "Poblacion", "nan"):
            continue
        ciudad = str(ciudad).strip()

        series = {}
        for ano, cols in columnas_por_ano.items():
            vals = df.iloc[idx, cols[:52]].apply(_limpiar_valor)
            series[ano] = pd.Series(vals.values, dtype=float)

        if series[2025].sum() == 0:
            continue

        if ciudad not in datos_por_ciudad:
            datos_por_ciudad[ciudad] = {
                'estado': estado, 'codigos': [],
                'df_23': pd.Series([0.0]*52),
                'df_24': pd.Series([0.0]*52),
                'df_25': pd.Series([0.0]*52),
            }
        datos_por_ciudad[ciudad]['codigos'].append(df.iloc[idx, 0])
        datos_por_ciudad[ciudad]['df_23'] += series[2023]
        datos_por_ciudad[ciudad]['df_24'] += series[2024]
        datos_por_ciudad[ciudad]['df_25'] += series[2025]

    return datos_por_ciudad
datos_por_ciudad = agrupar_ciudades(df_demanda, fila_anos, fila_enc)
st.success(f" {len(datos_por_ciudad)} ciudades con datos")

# ---------- 4. MODELADO (UNA sola vez, cacheado) ----------
@st.cache_data
def modelar_ciudades(datos_por_ciudad):
    resultados = {}
    barra = st.progress(0, text="Modelando ciudades...")
    items = list(datos_por_ciudad.items())
    for i, (ciudad, datos) in enumerate(items):
        barra.progress((i+1)/len(items), text=f"Modelando {ciudad}...")
        try:
            serie = pd.concat([datos['df_23'], datos['df_24'], datos['df_25']],
                              ignore_index=True).values.astype(float)
            serie = pd.Series(serie, index=pd.date_range('2023-01-01', periods=156, freq='W'))
            serie = serie.replace(0, np.nan).interpolate().fillna(0)
            serie_log = np.log(serie.clip(lower=1e-9))

            modelo = ExponentialSmoothing(serie_log, trend='add', seasonal='add',
                                          seasonal_periods=52).fit()
            pred_log = modelo.forecast(52)
            pred = np.exp(np.maximum(pred_log.values, 0))
            total_2026 = float(pred.sum())

            resultados[ciudad] = {
                'ciudad': ciudad, 'estado': datos['estado'],
                'num_sucursales': len(datos['codigos']),
                'total_2023': float(datos['df_23'].sum()),
                'total_2024': float(datos['df_24'].sum()),
                'total_2025': float(datos['df_25'].sum()),
                'prediccion_2026': total_2026,
                'crecimiento_25_26': ((total_2026 - datos['df_25'].sum()) / datos['df_25'].sum() * 100) if datos['df_25'].sum() > 0 else 0,
                'predicciones_semanales': pred,
                'serie_temporal': serie,
            }
        except Exception as e:
            st.warning(f" {ciudad}: {e}")
    barra.empty()
    return resultados

resultados = modelar_ciudades(datos_por_ciudad)

# ---------- 5. VISUALIZACIÓN ----------

st.subheader(" Top ciudades")

if not resultados:
    st.error("No se modeló ninguna ciudad. Revisa los warnings de arriba.")
    st.stop()

df_res = pd.DataFrame([
    {k: v for k, v in r.items() if k not in ('predicciones_semanales', 'serie_temporal')}
    for r in resultados.values()
])

if 'prediccion_2026' not in df_res.columns:
    st.error(f"Columnas inesperadas: {list(df_res.columns)}")
    st.stop()

df_res = df_res.sort_values('prediccion_2026', ascending=False)
st.dataframe(df_res, use_container_width=True)

import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.hist(df_res['crecimiento_25_26'].dropna(), bins=40)
ax.set_title("Distribución de crecimiento 2025→2026")
st.pyplot(fig)
