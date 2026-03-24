
#....
def clean(reg):
    return{
        "nombre": normalize_name(reg["nombre"]),
        "activo": bool(reg["activo"]),
        "monto_mxn": to_mxn(reg["monto"],tasa=1.0),
    }
    
celan = [celan(r) for r in raw if r.get["activo"]==True]
