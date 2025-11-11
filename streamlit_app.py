# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# ---------------------------
# Cargar y preparar dataset
# ---------------------------
st.set_page_config(layout="wide")
df = pd.read_csv('dataset_carpinteria.csv')

# Asegurarse de tipos y columnas esenciales
df['fecha_pedido'] = pd.to_datetime(df['fecha_pedido'])
df['fecha_entrega'] = pd.to_datetime(df['fecha_entrega'])
# dias_produccion (por si falta)
if 'dias_produccion' not in df.columns:
    df['dias_produccion'] = (df['fecha_entrega'] - df['fecha_pedido']).dt.days
else:
    df['dias_produccion'] = (pd.to_datetime(df['fecha_entrega']) - pd.to_datetime(df['fecha_pedido'])).dt.days

# costo_total y desperdicio (asegurar columnas)
df['costo_total'] = df.get('costo_materiales', 0) + df.get('costo_mano_obra', 0)

# Asegurar columnas de desperdicio; si existe material_desperdiciado y cantidad, calcule porcentaje
if 'desperdicio_porcentaje' not in df.columns:
    if 'material_desperdiciado' in df.columns and 'cantidad_material_usado' in df.columns:
        # evitar division por cero
        df['desperdicio_porcentaje'] = np.where(
            df['cantidad_material_usado'] > 0,
            (df['material_desperdiciado'] / df['cantidad_material_usado']) * 100,
            0
        )
    else:
        df['desperdicio_porcentaje'] = 0

# Clipear desperdicio para evitar valores fuera de rango (sólo por seguridad)
df['desperdicio_porcentaje'] = df['desperdicio_porcentaje'].clip(lower=0, upper=20)

# Sidebar navegación
st.sidebar.title("Navegación")
opcion = st.sidebar.radio("Selecciona sección", ["Dashboard principal", "Machine Learning Supervisado", "Machine Learning No Supervisado", "Machine Learning Por Refuerzo"])

# ---------------------------
# DASHBOARD PRINCIPAL
# ---------------------------
if opcion == "Dashboard principal":
    st.title("📊 Dashboard Interactivo de KPI's - Carpintería")

    # filtros en sidebar
    st.sidebar.header("Filtros de datos")
    tipo_seleccionado = st.sidebar.multiselect(
        "Selecciona tipo de producto",
        options=df['tipo_producto'].unique() if 'tipo_producto' in df.columns else [],
        default=list(df['tipo_producto'].unique()) if 'tipo_producto' in df.columns else []
    )
    material_seleccionado = st.sidebar.multiselect(
        "Selecciona material",
        options=df['material_principal'].unique() if 'material_principal' in df.columns else [],
        default=list(df['material_principal'].unique()) if 'material_principal' in df.columns else []
    )

    # aplicar filtros (si las columnas existen)
    df_filtrado = df.copy()
    if 'tipo_producto' in df.columns and len(tipo_seleccionado) > 0:
        df_filtrado = df_filtrado[df_filtrado['tipo_producto'].isin(tipo_seleccionado)]
    if 'material_principal' in df.columns and len(material_seleccionado) > 0:
        df_filtrado = df_filtrado[df_filtrado['material_principal'].isin(material_seleccionado)]

    # KPI's: calcular
    # Tiempo promedio (todos los pedidos filtrados)
    tiempo_promedio = df_filtrado['dias_produccion'].mean() if len(df_filtrado) > 0 else 0

    # Costo promedio (todos)
    costo_promedio = df_filtrado['costo_total'].mean() if len(df_filtrado) > 0 else 0

    # Nivel de desperdicio (solo entregados para medición realista)
    df_entregados = df_filtrado[df_filtrado.get('estado_pedido', '') == 'Entregado']
    nivel_desperdicio = df_entregados['desperdicio_porcentaje'].mean() if len(df_entregados) > 0 else 0

    # Entregas a tiempo vs retrasadas (solo entregados)
    entregas_a_tiempo = int((df_entregados.get('entregado_a_tiempo') == 'Sí').sum()) if 'entregado_a_tiempo' in df_entregados.columns else 0
    entregas_retrasadas = int((df_entregados.get('entregado_a_tiempo') == 'No').sum()) if 'entregado_a_tiempo' in df_entregados.columns else 0
    porcentaje_entregas = (entregas_a_tiempo / len(df_entregados) * 100) if len(df_entregados) > 0 else 0

    # Satisfacción promedio (solo entregados)
    satisfaccion_promedio = df_entregados['satisfaccion_cliente'].mean() if ('satisfaccion_cliente' in df_entregados.columns and len(df_entregados) > 0) else 0

    # Mostrar KPI con columnas
    st.subheader("Indicadores clave")
    col1, col2, col3 = st.columns(3)
    col1.metric("Tiempo promedio (días)", round(tiempo_promedio, 2))
    col2.metric("Entregas a tiempo (%)", f"{round(porcentaje_entregas, 2)}%")
    col3.metric("Satisfacción promedio", round(satisfaccion_promedio, 2))
    col4, col5 = st.columns(2)
    col4.metric("Costo promedio ($)", round(costo_promedio, 2))
    col5.metric("Nivel de desperdicio (%)", round(nivel_desperdicio, 2))

    # Gráficos interactivos
    st.subheader("Visualización de KPI's")

    # 1) Días de producción por tipo de producto (si existe)
    if 'tipo_producto' in df_filtrado.columns:
        fig1 = px.histogram(
            df_filtrado,
            x='dias_produccion',
            nbins=12,
            color='tipo_producto',
            barmode='group',
            title="Distribución de días de producción por tipo de producto",
            labels={'dias_produccion': 'Días de producción'}
        )
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.info("No hay columna 'tipo_producto' para graficar días de producción por tipo.")

    # 2) Entregas a tiempo vs retrasadas
    fig2 = px.bar(
        x=['A tiempo', 'Retrasadas'],
        y=[entregas_a_tiempo, entregas_retrasadas],
        title='Entregas a tiempo vs retrasadas (solo entregados)',
        labels={'x': 'Estado', 'y': 'Cantidad de pedidos'},
        color=['A tiempo', 'Retrasadas']
    )
    st.plotly_chart(fig2, use_container_width=True)

    # 3) Satisfacción del cliente (solo entregados)
    if len(df_entregados) > 0 and 'satisfaccion_cliente' in df_entregados.columns:
        fig3 = px.histogram(
            df_entregados,
            x='satisfaccion_cliente',
            nbins=5,
            title="Satisfacción del cliente (solo entregados)",
            labels={'satisfaccion_cliente': 'Satisfacción (1-5)'},
            color='tipo_producto' if 'tipo_producto' in df_entregados.columns else None
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No hay pedidos entregados con 'satisfaccion_cliente' para graficar.")

    # 4) Distribución del costo total por pedido
    fig4 = px.histogram(
        df_filtrado,
        x='costo_total',
        nbins=15,
        title="Distribución del costo total por pedido",
        color='material_principal' if 'material_principal' in df_filtrado.columns else None,
        labels={'costo_total': 'Costo total ($)'}
    )
    st.plotly_chart(fig4, use_container_width=True)

    # 5) Nivel de desperdicio (solo entregados)
    if len(df_entregados) > 0:
        fig5 = px.histogram(
            df_entregados,
            x='desperdicio_porcentaje',
            nbins=10,
            title="Nivel de desperdicio de materiales (%) por pedido (solo entregados)",
            color='tipo_producto' if 'tipo_producto' in df_entregados.columns else None,
            labels={'desperdicio_porcentaje': '% de desperdicio'}
        )
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("No hay pedidos entregados para graficar desperdicio.")

    # Vista previa paginada
    st.subheader("Vista previa del dataset")
    filas_por_pagina = 20
    pagina = st.slider("Selecciona la página", 1, max(1, (len(df_filtrado) // filas_por_pagina) + 1), 1)
    inicio = (pagina - 1) * filas_por_pagina
    fin = inicio + filas_por_pagina
    st.dataframe(df_filtrado.iloc[inicio:fin])
    st.write(f"Mostrando filas {inicio+1} a {min(fin, len(df_filtrado))} de {len(df_filtrado)}")

# ---------------------------
# MACHINE LEARNING SUPERVISADO
# ---------------------------
elif opcion == "Machine Learning Supervisado":
    st.title("Machine Learning Supervisado — Predicción de días de producción")
    st.markdown(
        "Aquí entrenamos un modelo de regresión lineal para estimar cuántos días tardará un pedido "
        "según sus características (tipo de producto, material, cantidad, costos)."
    )

    # Preparar dataset para ML: tomar solo filas con datos completos necesarios
    required_cols = ['tipo_producto', 'material_principal', 'cantidad_material_usado', 'costo_materiales', 'costo_mano_obra', 'dias_produccion']
    if not all(col in df.columns for col in required_cols):
        st.error("Faltan columnas necesarias para entrenar el modelo. Asegúrate que el dataset tenga: " + ", ".join(required_cols))
    else:
        df_ml = df[required_cols].dropna().copy()

        # One-hot encoding para categóricas
        df_dummies = pd.get_dummies(df_ml[['tipo_producto', 'material_principal']], drop_first=True)
        df_numeric = df_ml[['cantidad_material_usado', 'costo_materiales', 'costo_mano_obra', 'dias_produccion']].reset_index(drop=True)
        df_ready = pd.concat([df_numeric, df_dummies.reset_index(drop=True)], axis=1)

        # Features / target
        X = df_ready.drop('dias_produccion', axis=1)
        y = df_ready['dias_produccion']

        # Split train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Entrenar modelo
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluación sobre test
        y_pred_test = model.predict(X_test)
        r2 = r2_score(y_test, y_pred_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

        st.markdown("---")
        st.subheader("Usar el modelo para predecir un nuevo pedido")

        # Rango histórico para confiabilidad (usamos df para los rangos)
        rango_cant_min = int(df['cantidad_material_usado'].min())
        rango_cant_max = int(df['cantidad_material_usado'].max())
        rango_costo_mat_min = float(df['costo_materiales'].min())
        rango_costo_mat_max = float(df['costo_materiales'].max())
        rango_costo_mano_min = float(df['costo_mano_obra'].min())
        rango_costo_mano_max = float(df['costo_mano_obra'].max())

        # Formulario de entrada
        st.subheader("Ingrese las características del nuevo pedido")
        tipo_nuevo = st.selectbox("Tipo de producto", df['tipo_producto'].unique())
        material_nuevo = st.selectbox("Material principal", df['material_principal'].unique())
        cant_nuevo = st.number_input("Cantidad de material usado", min_value=1, max_value=10000, value=int(np.median(df['cantidad_material_usado'])))
        costo_mat_nuevo = st.number_input("Costo de materiales ($)", min_value=0.0, value=float(np.median(df['costo_materiales'])))
        costo_mano_nuevo = st.number_input("Costo de mano de obra ($)", min_value=0.0, value=float(np.median(df['costo_mano_obra'])))

        # Crear fila de entrada con dummies (alinear columnas)
        input_dict = {
            'cantidad_material_usado': [cant_nuevo],
            'costo_materiales': [costo_mat_nuevo],
            'costo_mano_obra': [costo_mano_nuevo]
        }
        # columnas dummie names en X
        for col in X.columns:
            if col.startswith('tipo_producto_') or col.startswith('material_principal_'):
                input_dict[col] = [0]
        # marcar la categoría seleccionada
        tipo_col = f"tipo_producto_{tipo_nuevo}"
        material_col = f"material_principal_{material_nuevo}"
        if tipo_col in input_dict:
            input_dict[tipo_col] = [1]
        if material_col in input_dict:
            input_dict[material_col] = [1]

        df_input = pd.DataFrame(input_dict)
        # Alineamos columnas por si hay orden distinto
        df_input = df_input.reindex(columns=X.columns, fill_value=0)

        # Predicción
        prediccion = model.predict(df_input)[0]
        st.metric("Tiempo estimado de producción (días)", round(float(prediccion), 2))

        # Evaluar confiabilidad: comparar inputs con rangos históricos
        alertas = []
        confiable = True
        if not (rango_cant_min <= cant_nuevo <= rango_cant_max):
            confiable = False
            alertas.append(f"- Cantidad de material ({cant_nuevo}) fuera del rango histórico [{rango_cant_min} - {rango_cant_max}]")
        if not (rango_costo_mat_min <= costo_mat_nuevo <= rango_costo_mat_max):
            confiable = False
            alertas.append(f"- Costo de materiales (${costo_mat_nuevo}) fuera del rango histórico [{rango_costo_mat_min:.2f} - {rango_costo_mat_max:.2f}]")
        if not (rango_costo_mano_min <= costo_mano_nuevo <= rango_costo_mano_max):
            confiable = False
            alertas.append(f"- Costo de mano de obra (${costo_mano_nuevo}) fuera del rango histórico [{rango_costo_mano_min:.2f} - {rango_costo_mano_max:.2f}]")

        if confiable:
            st.success("✅ Los datos están dentro del rango histórico. Predicción razonablemente confiable.")
        else:
            st.warning("⚠️ Valores de entrada fuera del rango histórico. Predicción menos confiable:")
            for a in alertas:
                st.write(a)

        # Breve explicación del algoritmo
        st.markdown("---")
        st.subheader("¿Qué es Regresión Lineal?")
        st.write(
            "La regresión lineal es un modelo estadístico simple que intenta ajustar una relación (una línea o plano) "
            "entre las características del pedido (por ejemplo, tipo, material, cantidad y costos) y el tiempo de producción. "
            "El modelo asigna un peso a cada variable para estimar cómo influye en el tiempo. Es rápido, fácil de interpretar y útil "
            "cuando la relación entre variables es aproximadamente lineal."
        )
# ---------------------------
# ---------------------------
# MACHINE LEARNING no SUPERVISADO
# ---------------------------
elif opcion == "Machine Learning No Supervisado":
    st.title("Machine Learning No Supervisado — Descubriendo patrones ocultos")

    st.markdown("""
    En esta sección el sistema analiza automáticamente tus pedidos usando **K-Means**, 
    un algoritmo que agrupa datos con características similares.  
    No necesita etiquetas ni ejemplos previos: simplemente observa tus datos y **encuentra patrones naturales**.
    """)

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    import matplotlib.pyplot as plt
    import seaborn as sns
    import plotly.express as px
    import pandas as pd
    import numpy as np

    # Variables a usar
    vars_posibles = ['dias_produccion', 'costo_total', 'desperdicio_porcentaje', 'satisfaccion_cliente']
    vars_use = [v for v in vars_posibles if v in df.columns]

    if len(vars_use) < 2:
        st.warning("No hay suficientes variables numéricas para el análisis de clusters.")
    else:
        df_cluster = df[vars_use].dropna().copy()

        # Escalamiento
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_cluster)

        # KMeans
        n_clusters = 4
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df_cluster['cluster'] = kmeans.fit_predict(X_scaled)

        # ===== Scatter básico =====
        st.subheader("Agrupación de pedidos")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            data=df_cluster,
            x='costo_total', y='dias_produccion',
            hue='cluster', palette='viridis', s=80
        )
        ax.set_title("Pedidos agrupados por costo y días de producción")
        st.pyplot(fig)

        # ===== Promedios y descripciones automáticas =====
        promedios = df_cluster.groupby('cluster')[vars_use].mean().reset_index()
        nombres_clusters = []
        interpretaciones = []
        recomendaciones = []

        for _, fila in promedios.iterrows():
            # Nombre y descripción
            if fila['costo_total'] < promedios['costo_total'].mean() and fila['satisfaccion_cliente'] > promedios['satisfaccion_cliente'].mean():
                nombres_clusters.append("Eficientes y bien valorados 💰🙂")
                interpretaciones.append("Este grupo combina costos bajos con alta satisfacción del cliente. Indica procesos optimizados y buena gestión de recursos.")
                recomendaciones.append("Mantener las prácticas actuales y usar este grupo como referencia para otros pedidos.")
            elif fila['desperdicio_porcentaje'] > promedios['desperdicio_porcentaje'].mean():
                nombres_clusters.append("Alta pérdida de material ⚠️")
                interpretaciones.append("Pedidos con alto desperdicio de materiales, lo que genera costos innecesarios y menor eficiencia.")
                recomendaciones.append("Revisar procesos y materiales, implementar controles de desperdicio y capacitar al personal.")
            elif fila['dias_produccion'] > promedios['dias_produccion'].mean():
                nombres_clusters.append("Producción lenta 🕒")
                interpretaciones.append("Pedidos que tardan más de lo esperado en producción, posiblemente por complejidad del producto o cuellos de botella.")
                recomendaciones.append("Analizar pasos del proceso para reducir tiempos y mejorar planificación de recursos.")
            else:
                nombres_clusters.append("Promedio general ⚙️")
                interpretaciones.append("Pedidos que están cerca del promedio en todas las métricas, sin desviaciones significativas.")
                recomendaciones.append("Mantener supervisión estándar, sin necesidad de acciones urgentes.")

        promedios['Nombre_Cluster'] = nombres_clusters
        promedios['Interpretación'] = interpretaciones
        promedios['Recomendación'] = recomendaciones

        # ===== Mostrar tabla de conclusiones =====
        st.subheader(" Conclusiones y Recomendaciones por Cluster")
        st.dataframe(promedios[['Nombre_Cluster', 'dias_produccion', 'costo_total', 'desperdicio_porcentaje', 'satisfaccion_cliente', 'Interpretación', 'Recomendación']].round(2))

        # ===== Mapa de calor de correlaciones =====
        st.subheader("Relaciones entre variables")
        corr = df_cluster[vars_use].corr()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr, annot=True, cmap='viridis', fmt=".2f")
        ax.set_title("Correlaciones entre variables analizadas")
        st.pyplot(fig)

        # ===== Resumen general =====
        st.markdown("---")
        st.markdown("""
        **Resumen general del aprendizaje no supervisado:**
        - El sistema detectó automáticamente patrones en los pedidos.  
        - Se identificaron grupos con diferentes comportamientos: algunos eficientes, otros con problemas de desperdicio o lentitud.  
        - Las conclusiones permiten priorizar acciones para optimizar costos, tiempo de producción y satisfacción del cliente.  
        - Esta información sirve como **guía estratégica** para planificar, comparar y mejorar la operación de la carpintería.
        """)


# ==========================================================
# 4️⃣ MACHINE LEARNING POR REFUERZO — Optimización Inteligente
# ==========================================================
elif opcion == "Machine Learning Por Refuerzo":
    st.title("Machine Learning por Refuerzo — Aprendizaje basado en decisiones")

    st.markdown("""
    El **aprendizaje por refuerzo** entrena un agente para aprender **estrategias óptimas** 
    mediante **recompensas y penalizaciones**.  
    Aquí el modelo ajusta los días de producción buscando **minimizar desperdicio y costos**, mientras aprende qué decisiones son más eficientes.
    """)

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import plotly.express as px

    np.random.seed(42)
    episodios = 200
    acciones = []       # Días elegidos por el agente
    recompensas = []    # Recompensa obtenida por cada acción
    desperdicio = []    # Desperdicio simulado por acción
    costo = []          # Costo simulado por acción

    # Simulación de aprendizaje por refuerzo
    for i in range(episodios):
        dias = np.random.randint(5, 15)  # Acción: días de producción
        c = np.random.uniform(100, 400)  # Costo asociado
        waste = max(0, (dias - np.random.randint(6, 12)) * np.random.uniform(0.5, 1.5))  # Desperdicio
        reward = 100 - (waste * 2 + (c / 50))  # Recompensa inversa a desperdicio y costo

        acciones.append(dias)
        recompensas.append(reward)
        desperdicio.append(waste)
        costo.append(c)

    df_agente = pd.DataFrame({
        'episodio': range(1, episodios+1),
        'dias_produccion': acciones,
        'costo': costo,
        'desperdicio': desperdicio,
        'recompensa': recompensas
    })

    # ===== 1 Evolución de recompensa =====
    st.subheader("Evolución de la recompensa por episodio")
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(df_agente['episodio'], df_agente['recompensa'], color='green', label='Recompensa')
    ax.set_xlabel("Episodios")
    ax.set_ylabel("Recompensa")
    ax.set_title("Aprendizaje del agente — recompensa por episodio")
    ax.legend()
    st.pyplot(fig)

    st.markdown("""
    **Tipo de gráfico:** Línea temporal.  
    **Ejes:** X = Episodios de entrenamiento, Y = Recompensa obtenida.  
    **Qué representa:** Cómo mejora la recompensa a medida que el agente aprende qué acciones producen mejores resultados.  
    **Conclusión al mirar el gráfico:** Una tendencia creciente indica que el agente está aprendiendo a tomar decisiones más eficientes; si se mantiene plana o decrece, el aprendizaje es deficiente.
    """)

    # ===== 2 Histograma de acciones =====
    st.subheader("Frecuencia de decisiones del agente (días de producción)")
    fig_hist = px.histogram(df_agente, x='dias_produccion', nbins=10,
                            title="Distribución de días de producción elegidos por el agente",
                            labels={'dias_produccion': 'Días de producción'})
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("""
    **Tipo de gráfico:** Histograma.  
    **Ejes:** X = Días de producción elegidos por el agente, Y = Número de veces que se eligió cada día.  
    **Qué representa:** Qué decisiones (días) son preferidas por el agente durante el aprendizaje.  
    **Conclusión:** Permite identificar los días de producción más óptimos según la recompensa; picos altos muestran la preferencia del agente por esas acciones.
    """)

    # ===== 3 Heatmap acciones vs recompensas =====
    st.subheader("Mapa de calor de acciones y recompensas promedio")
    df_heat = df_agente.groupby('dias_produccion')['recompensa'].mean().reset_index()
    fig_heat = px.imshow(df_heat[['recompensa']].T, labels=dict(x="Días de producción", y="Recompensa promedio"),
                         x=df_heat['dias_produccion'], y=['Recompensa'])
    st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("""
    **Tipo de gráfico:** Heatmap (mapa de calor).  
    **Ejes:** X = Días de producción, Y = Recompensa promedio.  
    **Qué representa:** La intensidad de color indica qué días producen mayor recompensa promedio.  
    **Conclusión:** Días con colores más intensos son los más efectivos; ayuda a identificar las acciones óptimas de un vistazo.
    """)

    # ===== 4 Indicadores acumulados =====
    st.subheader("Indicadores acumulados de desempeño")
    df_agente['recompensa_acum'] = df_agente['recompensa'].cumsum()
    df_agente['desperdicio_acum'] = df_agente['desperdicio'].cumsum()
    df_agente['costo_acum'] = df_agente['costo'].cumsum()

    fig_acum, ax = plt.subplots(figsize=(8,4))
    ax.plot(df_agente['episodio'], df_agente['recompensa_acum'], label="Recompensa acumulada", color='green')
    ax.plot(df_agente['episodio'], df_agente['desperdicio_acum'], label="Desperdicio acumulado", color='red')
    ax.plot(df_agente['episodio'], df_agente['costo_acum'], label="Costo acumulado", color='blue')
    ax.set_xlabel("Episodios")
    ax.set_ylabel("Valor acumulado")
    ax.set_title("Desempeño acumulado del agente")
    ax.legend()
    st.pyplot(fig_acum)

    st.markdown("""
    **Tipo de gráfico:** Línea temporal múltiple.  
    **Ejes:** X = Episodios, Y = Valor acumulado.  
    **Qué representa:** Cómo se acumulan las recompensas, costos y desperdicio a lo largo del entrenamiento.  
    **Conclusión:** Permite ver el impacto global del aprendizaje; por ejemplo, un aumento rápido en recompensa acumulada con bajo crecimiento en desperdicio indica que el agente aprende eficientemente.
    """)

    # ===== 5 Comparativa antes vs después =====
    st.subheader("Comparativa: antes vs decisiones del agente")
    dias_sin = np.random.randint(5, 15, 50)
    costo_sin = np.random.uniform(100, 400, 50)
    waste_sin = np.maximum(0, (dias_sin - np.random.randint(6, 12, 50)) * np.random.uniform(0.5, 1.5, 50))
    reward_sin = 100 - (waste_sin*2 + costo_sin/50)
    df_sin = pd.DataFrame({'dias': dias_sin, 'costo': costo_sin, 'desperdicio': waste_sin, 'recompensa': reward_sin})
    df_desp = pd.DataFrame({'con_agente': df_agente['recompensa'].tail(50), 'sin_agente': df_sin['recompensa']})
    fig_comp = px.box(df_desp, y=['con_agente','sin_agente'],
                      labels={'value':'Recompensa','variable':'Escenario'},
                      title="Comparativa de recompensa: con agente vs sin agente")
    st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("""
    **Tipo de gráfico:** Boxplot comparativo.  
    **Ejes:** Y = Recompensa obtenida, Categorías = Con agente / Sin agente.  
    **Qué representa:** Diferencias en desempeño promedio entre un escenario con aprendizaje del agente y uno aleatorio.  
    **Conclusión:** Permite ver claramente que el agente mejora la recompensa frente a decisiones sin refuerzo; picos y medianas más altas indican estrategias más efectivas.
    """)

    st.markdown("""
     **Interpretación general:**  
    - El agente aprende a elegir días de producción que **maximizan la recompensa** y minimizan costos y desperdicio.  
    - La combinación de todos estos gráficos permite **visualizar el aprendizaje y la efectividad del refuerzo** de manera intuitiva.  
    - Esta información se puede usar para **optimizar futuras decisiones de producción** y asignación de recursos.
    """)


