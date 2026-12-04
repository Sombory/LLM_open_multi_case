-- Reclamos de texto libre. ILUSTRATIVA: reemplazar por la tabla real de CRM/tickets.
-- El texto puede traer datos personales: enmascarar antes de usarlo fuera del entorno productivo.
SELECT id_reclamo, canal, texto, motivo_real
FROM <db>.<schema>.<tabla_reclamos>
WHERE fecha_alta >= DATEADD(month, -1, %(business_date)s);
