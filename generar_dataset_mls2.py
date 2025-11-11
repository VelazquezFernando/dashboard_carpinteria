import random
import pandas as pd
from datetime import datetime, timedelta

# Datos de ejemplo
tipos_producto = ['Mesa', 'Silla', 'Estantería', 'Puerta']
materiales = ['Madera', 'MDF', 'Pino', 'Roble']

data = []

for i in range(50000):
    fecha_pedido = datetime(2025, 9, 1) + timedelta(days=random.randint(0, 60))
    dias_produccion = random.randint(3, 15)
    fecha_entrega = fecha_pedido + timedelta(days=dias_produccion)
    tipo = random.choice(tipos_producto)
    material = random.choice(materiales)
    cantidad_material = random.randint(5, 50)
    costo_mat = round(cantidad_material * random.uniform(5, 15), 2)
    costo_mano = round(random.uniform(20, 100), 2)
    entregado_a_tiempo = random.choice(['Sí','No'])
    estado_pedido = random.choice(['Entregado','En proceso'])

    # -----------------------
    # Satisfacción del cliente
    # -----------------------
    if estado_pedido == 'Entregado':
        prob_satisf = random.random()
        if prob_satisf < 0.025:  # 2.5% insatisfechos
            satisfaccion = random.randint(1,2)
        elif prob_satisf < 0.85:  # 82.5% mayoría
            satisfaccion = 4
        else:  # 15% minoría muy satisfecha
            satisfaccion = 5
    else:
        satisfaccion = None

    # -----------------------
    # Desperdicio de materiales
    # -----------------------
    if estado_pedido == 'Entregado':
        prob_desperdicio = random.random()
        if prob_desperdicio < 0.60:   # 60%
            desperdicio_pct = 5
        elif prob_desperdicio < 0.70: # 10%
            desperdicio_pct = 10
        elif prob_desperdicio < 0.90: # 20%
            desperdicio_pct = 15
        else:                         # 10%
            desperdicio_pct = 20
        
        material_desperdiciado = round(cantidad_material * desperdicio_pct / 100)
    else:
        material_desperdiciado = 0
        desperdicio_pct = 0

    desperdicio_porcentaje = (material_desperdiciado / cantidad_material) * 100

    # -----------------------
    # Guardar fila
    # -----------------------
    data.append([
        fecha_pedido, fecha_entrega, tipo, material, cantidad_material, 
        costo_mat, costo_mano, dias_produccion, entregado_a_tiempo,
        estado_pedido, satisfaccion, material_desperdiciado, desperdicio_porcentaje
    ])

# -----------------------
# Crear DataFrame y CSV
# -----------------------
df = pd.DataFrame(data, columns=[
    'fecha_pedido','fecha_entrega','tipo_producto','material_principal',
    'cantidad_material_usado','costo_materiales','costo_mano_obra',
    'dias_produccion','entregado_a_tiempo','estado_pedido',
    'satisfaccion_cliente','material_desperdiciado','desperdicio_porcentaje'
])

df.to_csv('dataset_carpinteria.csv', index=False)
print("Dataset generado correctamente.")
