import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import matplotlib.pyplot as plt
#from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Pronóstico Demanda 2026", layout="wide")
st.title(" Pronóstico de Demanda 2026")

# ---------- 1. CARGA DE DATOS (cacheada) ----------
@st.cache_data
def cargar_excel(archivo):
    return pd.read_excel(archivo, header=None)

archivo = st.file_uploader("sube archivo", type=["xlsx"])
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

            modelo = ExponentialSmoothing(serie_log, trend='add', seasonal='add', damped_trend = True,
                                          seasonal_periods=52).fit()
            pred_log = modelo.forecast(52)
              # ← NUEVO: limitar a 1.5x el máximo histórico
            max_log_historico = np.log(serie.max() * 1.5 + 1)
            pred_log_clipped = np.clip(pred_log.values, 0, max_log_historico)
            pred = np.exp(np.maximum(pred_log.values, 0))
            total_2026 = float(pred.sum())
            
            #obtener fitvalues en log
            fit_val_log = modelo.fittedvalues
            fit_clean = fit_val_log.dropna()
            
            #des-transforma
            fit_val = np.exp(np.maximum(fit_clean, 0))
            
            #alinear fechas para calcular residuos
            fechas_comunes = fit_val.index.intersection(serie.index)
            reales_alineado = serie[fechas_comunes]
            fitted_alineado = fit_val[fechas_comunes]
            
            #calcular residuo en escala original
            residuo = reales_alineado.values - fitted_alineado.values
            
            #calcular metricas 
            mae = np.mean(np.abs(residuo))
            rmse = np.sqrt(np.mean(residuo**2))
            denominador = (np.abs(reales_alineado.values)+np.abs(fitted_alineado.values))/2
            smape = np.mean(np.abs(residuo)/ (denominador+1e-6))*100
            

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
                'mae': mae,
                'rmse': rmse,
                'smape': smape,
                'fitted_values':fit_val
            }
        except Exception as e:
            st.warning(f" {ciudad}: {e}")
    barra.empty()
    return resultados

resultados = modelar_ciudades(datos_por_ciudad)


#----------- 5. AGREGAR METRICA GLOBAL-----------

df_m = pd.DataFrame([{
    'ciudad': v['ciudad'], 'estado': v['estado'], 'total_2025': v['total_2025'], 
    'smape': v['smape'], 'mae': v['mae'], 'rmse': v['rmse']}
    for v in resultados.values(
            )])

#smape global
smape_global = (df_m['smape'] * df_m['total_2025']).sum()/df_m['total_2025'].sum()

col1, = st.columns(1)

with col1:
    with st.container(border=True):
        st.metric(
            label = "sMAPE del modelo",
            value = f"{smape_global:.1f}%",
            delta = "bueno" if smape_global < 20 else "revisar",
            delta_color = "normal" if smape_global < 20 else "inverse"
            )


# ---------- 5. VISUALIZACIÓN ----------

st.subheader(" Top ciudades")

if not resultados:
    st.error("No se modeló ninguna ciudad. Revisa los warnings de arriba.")
    st.stop()

df_res = pd.DataFrame([
    {k: v for k, v in r.items() if k not in ('predicciones_semanales', 'serie_temporal','fitted_values')}
    for r in resultados.values()
])

if 'prediccion_2026' not in df_res.columns:
    st.error(f"Columnas inesperadas: {list(df_res.columns)}")
    st.stop()

df_res = df_res.sort_values('prediccion_2026', ascending=False)
st.dataframe(df_res, use_container_width=True)

#import matplotlib.pyplot as plt
st.subheader(" Prediccion de crecimiento lineal ")

ciudad_sel = st.selectbox("Elige una ciudad", sorted(resultados.keys()))
v = resultados[ciudad_sel]

semanas = list(range(1, 53))
pred_2026 = pd.Series(np.asarray(v['predicciones_semanales']).ravel(), index=semanas)
pred_2026.index.name = "Semana"

st.line_chart(pred_2026)

# Sumar predicciones semanales de todas las ciudades
# Sumar predicciones de todas las ciudades
pred_total = None
for v in resultados.values():
    arr = np.asarray(v['predicciones_semanales']).ravel()
    pred_total = arr.copy() if pred_total is None else pred_total + arr

# Selector de rango de semanas
sem_inicio, sem_fin = st.slider(
    "Selecciona el rango de semanas",
    min_value=1, max_value=52, value=(1, 52)
)

# Filtrar por rango
semanas = list(range(sem_inicio, sem_fin + 1))
serie_general = pd.Series(pred_total[sem_inicio-1:sem_fin], index=semanas)
serie_general.index.name = "Semana"

st.line_chart(serie_general)

# ---------- 8. SIMULACIÓN MONTE CARLO (DISTRIBUCIÓN DE RESULTADOS) ----------

st.subheader("🎲 Simulación de escenarios 2026 (Monte Carlo)")

# 1. Meta (target) editable
total_2026_base = sum(v['prediccion_2026'] for v in resultados.values())
target = st.number_input(
    "Meta de ingresos/demanda 2026 ($)",
    value=float(total_2026_base),
    step=1_000_000.0,
    format="%.0f"
)

# 2. Estimar incertidumbre a partir del sMAPE global
# Usamos el sMAPE como proxy del coeficiente de variación (CV)
cv = smape_global / 100.0  # ej. 9.6% → 0.096

# 3. Simular 10,000 escenarios (log-normal para positivos y sesgados)
n_sim = 10000
np.random.seed(42)  # reproducibilidad
# log-normal con media = total_2026_base y CV = cv
sigma = np.sqrt(np.log(1 + cv**2))
mu = np.log(total_2026_base) - sigma**2 / 2
escenarios = np.random.lognormal(mean=mu, sigma=sigma, size=n_sim)

# 4. Probabilidad de superar la meta
pct_above = (escenarios >= target).mean() * 100

st.write(f"**Probabilidad de superar la meta ({target:,.0f}): {pct_above:.0f}%**")

# 5. Gráfico estilo dashboard
fig, ax = plt.subplots(figsize=(10, 5))

# Histograma dividido en dos colores
bins = np.linspace(escenarios.min(), escenarios.max(), 40)
counts, edges, patches = ax.hist(escenarios, bins=bins, edgecolor='black', alpha=0.9)

# Pintar barras: naranja si supera target, gris si no
for patch, left_edge in zip(patches, edges[:-1]):
    if left_edge >= target:
        patch.set_facecolor('#ff7f0e')  # naranja
    else:
        patch.set_facecolor('#555555')  # gris

# Línea vertical del target
ax.axvline(target, color='white', linestyle='--', linewidth=2)
ax.text(target, ax.get_ylim()[1]*0.95, f" Target {target/1e6:.2f}M",
        color='white', fontsize=10, fontweight='bold')

# Etiquetas
ax.set_xlabel("Ingresos / Demanda 2026")
ax.set_ylabel("Número de escenarios simulados")
ax.set_title(f"Resultados simulados 2026 — {pct_above:.0f}% superan la meta")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x/1e6:.2f}M"))

# Leyenda manual
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#ff7f0e', label='Above target'),
    Patch(facecolor='#555555', label='Below target'),
]
ax.legend(handles=legend_elements, loc='upper right')

st.pyplot(fig)

# 6. Percentiles clave (opcional)
p10, p50, p90 = np.percentile(escenarios, [10, 50, 90])
c1, c2, c3 = st.columns(3)
c1.metric("P10 (pesimista)", f"{p10:,.0f}")
c2.metric("P50 (mediana)", f"{p50:,.0f}")
c3.metric("P90 (optimista)", f"{p90:,.0f}")

#fig, ax = plt.subplots()
#ax.hist(df_res['crecimiento_25_26'].dropna(), bins=40)
#ax.set_title("Distribución de crecimiento 2025→2026")
#st.pyplot(fig)
