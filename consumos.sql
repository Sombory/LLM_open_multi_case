-- Descriptores de comercio distintos del período. ILUSTRATIVA.
SELECT id_trx, descriptor, monto, rubro_real
FROM <db>.<schema>.<tabla_transacciones>
WHERE business_date = %(business_date)s
QUALIFY ROW_NUMBER() OVER (PARTITION BY descriptor ORDER BY monto DESC) = 1;
