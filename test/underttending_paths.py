from pathlib import Path

BASE = Path(__file__).resolve().parent 
print(BASE)

raw = BASE / "data"/ "raw"
clean = BASE / "data / "clean"


raw.mkdir(parents = True , exist_ok = True)
clean.mkdir(parents = True, exist_ok = True)   

#escribir a un archivo txt
txt_path = raw / "notas.txt"
txt_path.write_tet ("cffffffff/")