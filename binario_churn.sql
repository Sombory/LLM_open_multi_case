-- Universo + features para el caso binario. Tablas y columnas son ILUSTRATIVAS:
-- reemplazar por las ABT reales (comportamiento financiero / tarjeta) que usan los modelos de DS.
-- Parámetro con sintaxis pyformat (%(business_date)s); alinear con la imagen get-data-sf si difiere.
SELECT
    id_cliente,                 -- usar id seudonimizado, nunca DNI/CUIL
    business_date,
    antiguedad_meses,
    consumos_mes_actual,
    var_consumos_3m_pct,
    dias_mora,
    reclamos_6m,
    productos_activos,
    usa_app,
    target_baja                 -- solo en experiments (en inference no existe)
FROM <db>.<schema>.<abt_clientes>
WHERE business_date = %(business_date)s;
