import streamlit as st
import altair as alt
import pandas as pd
import joblib
import plotly.express as px
import numpy as np
import requests

# ===================================
# CONFIGURACIÓN DE LA PÁGINA
# ===================================
st.set_page_config(
    page_title="Saludfarma",
    page_icon="💊",
    layout="wide"
)

# Primera parte: Logo y título
col1, col2 = st.columns([1, 2])

with col1:
    st.image("Saludfarma Logo.png", width=250)

with col2:
    st.markdown(
        "<h2 style='margin-top:20px;'> PharmAI</h2>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='font-size:16px; color:#6b7280; margin-top:-10px;'>💊 Sistema Inteligente de Predicción Farmacéutica</p>",
        unsafe_allow_html=True
    )

# ======================
# CARGA DE DATOS Y MODELO
# ======================
df = pd.read_csv("df_final.csv")
modelo = joblib.load("random_forest.pkl")

# ======================
# SELECTOR MEDICAMENTO
# ======================
medicamentos = sorted(df['Denominacion'].unique())
medicamento_seleccionado = st.selectbox(
    "Selecciona un medicamento",
    medicamentos
)

st.write("Has seleccionado:", medicamento_seleccionado)

# Filtrar medicamento seleccionado
df_med = df[df["Denominacion"] == medicamento_seleccionado].sort_values("Mes_num")
def asignar_estacion(mes):
    if mes in [12, 1, 2, 3]:
        return "Invierno"
    elif mes in [4, 5, 6]:
        return "Primavera"
    elif mes in [7, 8]:
        return "Verano"
    else:
        return "Otoño"

df_med["Estacion"] = df_med["Mes_num"].apply(asignar_estacion)
# Filtrar datos del medicamento seleccionado
df_filtrado = df[
    (df["Denominacion"] == medicamento_seleccionado)
]


# Constuir trabla CCAA - Ventas 
ventas_ccaa = []

for ccaa in [col for col in df.columns if col.startswith("CCAA_")]:
    
    ventas = df_med.loc[df_med[ccaa] == True, "Ventas_CCAA"].sum()
    
    ventas_ccaa.append({
        "CCAA": ccaa.replace("CCAA_", ""),
        "Ventas": ventas
    })

df_ccaa = pd.DataFrame(ventas_ccaa)
df_ccaa = df_ccaa.sort_values(
    by="Ventas",
    ascending=False
)

#Gráfico Ventas - Mes 
col1, col2 = st.columns([1.1, 1])


df_plot = df_filtrado.copy()

meses = {
    1: "Enero",
    2: "Febrero",
    3: "Marzo",
    4: "Abril",
    5: "Mayo",
    6: "Junio",
    7: "Julio",
    8: "Agosto",
    9: "Septiembre",
    10: "Octubre"
}

df_plot["Mes"] = df_plot["Mes_num"].map(meses)

chart = (
    alt.Chart(df_plot)
    .mark_line(
        color="#2ecc71",
        interpolate="monotone"
    )
    .encode(
        x=alt.X(
            "Mes:O",
            title=None,
            sort=[
                "Enero", "Febrero", "Marzo", "Abril",
                "Mayo", "Junio", "Julio", "Agosto",
                "Septiembre", "Octubre"
            ],
            axis=alt.Axis(labelAngle=0)
        ),
        y=alt.Y(
            "Ventas:Q",
            title=None
        )
    )
    .properties(height=300)
)
with col1:
    st.subheader("📈 Histórico de ventas anual")
    st.altair_chart(chart, use_container_width=True)
# Gráfico Ventas - CCAA

df_plot = df_ccaa.copy()

# Ordenar por ventas (importante para el degradado)
df_plot = df_plot.sort_values("Ventas", ascending=True)

chart = (
    alt.Chart(df_plot)
    .mark_bar()
    .encode(
        x=alt.X("Ventas:Q", title=None),
        y=alt.Y("CCAA:N", sort="-x", title=None),
        color=alt.Color(
            "Ventas:Q",
            scale=alt.Scale(
                scheme="oranges"),
                legend=None
        )
    )
    .properties(height=400)
)

with col2:
    st.subheader("🌍 Distribución de ventas anuales por Región")
    st.altair_chart(chart, use_container_width=True)
# ======================
# PREDICCIÓN
# ======================
ultimo = df_med.iloc[-1]

X_pred = pd.DataFrame([{
    "Lag_1": ultimo["Lag_1"],
    "Rolling_3": ultimo["Rolling_3"],
    "Pct_change": ultimo["Pct_change"],
    "Mes_num": ultimo["Mes_num"] + 1
}])

pred = modelo.predict(X_pred)[0]

col1, col2 = st.columns([1,3])
with col1:
    with st.container(border=True):
        st.subheader("Predicción ventas estimadas")
        st.metric("", round(pred, 2))
    

# Variación respecto al último mes
variacion = ((pred - ultimo["Ventas"]) / ultimo["Ventas"]) * 100

# Recomendación de negocio
with col2: 
    st.subheader("📦 Recomendación de stock")

    if variacion > 15:
        st.success(
            f"Se prevé un aumento de la demanda del {variacion:.1f}%. "
            "Se recomienda incrementar el stock disponible."
        )

    elif variacion < -15:
        st.warning(
            f"Se estima una reducción de la demanda del {abs(variacion):.1f}%. "
            "Podría ser conveniente ajustar el stock."
        )

    else:
        st.info(
            f"La variación esperada es del {variacion:.1f}%. "
            "Se recomienda mantener los niveles actuales de stock."
        )

# KPIs 
col1, col2, col3, col4 = st.columns(4)

# KPI 1
with col1:
    st.markdown(f"""
    <div style="
        padding: 18px;
        border-radius: 14px;
        background-color: #ffffff;
        border: 1px solid #e6e6e6;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        text-align: center;
        min-height: 135px;
    ">
        <div style="font-size:14px; color:#6b7280; margin-bottom:8px;">
            Última venta
        </div>
        <div style="font-size:28px; font-weight:700; color:#111827;">
            {round(ultimo['Ventas'], 0):.0f}
        </div>
    </div>
    """, unsafe_allow_html=True)

# KPI 2
with col2:
    st.markdown(f"""
    <div style="
        padding: 18px;
        border-radius: 14px;
        background-color: #ffffff;
        border: 1px solid #e6e6e6;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        text-align: center;
        min-height: 135px;
    ">
        <div style="font-size:14px; color:#6b7280; margin-bottom:8px;">
            Predicción
        </div>
        <div style="font-size:28px; font-weight:700; color:#111827;">
            {round(pred, 0):.0f}
        </div>
    </div>
    """, unsafe_allow_html=True)

# KPI 3
diferencia = pred - ultimo["Ventas"]
variacion = (diferencia / ultimo["Ventas"]) * 100
color = "#16a34a" if variacion >= 0 else "#dc2626"

with col3:
    st.markdown(f"""
    <div style="
        padding: 18px;
        border-radius: 14px;
        background-color: #ffffff;
        border: 1px solid #e6e6e6;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        text-align: center;
        min-height: 132px;
    ">
        <div style="font-size:14px; color:#6b7280; margin-bottom:8px;">
            Variación esperada
        </div>
        <div style="font-size:28px; font-weight:700; color:#111827;">
            {diferencia:.0f} unidades
        </div>
        <div style="font-size:13px; margin-top:6px; color:{color};">
            {variacion:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

#KPI 4
ranking = (
    df.groupby("Denominacion")["Venta Total"]
      .max()
      .sort_values(ascending=False)
      .reset_index()
)

ranking["Posicion"] = range(1, len(ranking) + 1)

# Buscar posición de forma segura
posicion_series = ranking.loc[
    ranking["Denominacion"] == medicamento_seleccionado,
    "Posicion"
]

if not posicion_series.empty:
    posicion = int(posicion_series.values[0])
else:
    posicion = "N/A"

total_medicamentos = len(ranking)

with col4:
    st.markdown(f"""
    <div style="
        padding: 18px;
        border-radius: 14px;
        background-color: #ffffff;
        border: 1px solid #e6e6e6;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        text-align: center;
        min-height: 132px;
    ">
        <div style="font-size:14px; color:#6b7280; margin-bottom:8px;">
            🏅 Ranking nacional
        </div>
        <div style="font-size:28px; font-weight:700; color:#111827;">
            {posicion}
        </div>
        <div style="font-size:13px; margin-top:6px; color:#6b7280;">
            de {total_medicamentos} medicamentos
        </div>
    </div>
    """, unsafe_allow_html=True)

col1, col2 = st.columns([1.5,3])
# Top 10 medicamentos
with col1:
    st.subheader("🏆 Top 10 medicamentos más vendidos")

    top10 = ranking.head(10)

    fig_top10 = px.bar(
        top10,
        x="Venta Total",
        y="Denominacion",
        orientation="h",
        color="Venta Total",
        color_continuous_scale="Greens"
    )

    fig_top10.update_layout(
        yaxis={'categoryorder':'total ascending'},
        xaxis_title="",
        yaxis_title="",
        xaxis=dict(
            showticklabels=False
        ),
    coloraxis_showscale=False
    )

    st.plotly_chart(
        fig_top10,
        use_container_width=True
    )

# Estacionalidad 
with col2: 
    st.subheader("🌸 Estacionalidad de ventas del medicamento seleccionado")

    # Agrupar por mes
    estacionalidad = (
        df_med.groupby("Estacion")["Ventas"]
        .mean()
        .reindex(["Invierno", "Primavera", "Verano", "Otoño"])
        .reset_index()
    )
    color_map = {
    "Invierno": "#3498db",   # azul
    "Primavera": "#2ecc71",  # verde
    "Verano": "#f39c12",     # naranja
    "Otoño": "#8e5a2b"       # marrón
}
    fig = px.bar(
        estacionalidad,
        x="Estacion",
        y="Ventas",
        text="Ventas",
        title="Ventas medias por estación del año",
        color= "Estacion",
        color_discrete_map=color_map
    )

    fig.update_traces(texttemplate='%{text:.0f}', textposition='outside')

    fig.update_layout(
        xaxis_title=None,
        yaxis_title=None,
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)


### Resumen de la información: 
tendencia = df_med["Ventas"].diff().mean()
variabilidad = df_med["Ventas"].std()
nivel = df_med["Ventas"].mean()

# Tendencia
if tendencia > 0:
    t_txt = "creciente"
elif tendencia < 0:
    t_txt = "decreciente"
else:
    t_txt = "estable"

# Variabilidad
if variabilidad > df_med["Ventas"].mean() * 0.3:
    v_txt = "alta variabilidad"
else:
    v_txt = "demanda estable"

# Nivel
if nivel > df["Ventas"].mean():
    n_txt = "alta demanda"
else:
    n_txt = "demanda moderada/baja"

st.subheader("💡 Resumen de la información")

### Texto:
st.info(f"""
📊 Este medicamento presenta:

- 📈 Tendencia: {t_txt}
- 📉 Volatilidad: {v_txt}
- 📦 Nivel de demanda: {n_txt}

🔮 La Predicción esperada para el próximo mes es de: {round(pred)} unidades
""")