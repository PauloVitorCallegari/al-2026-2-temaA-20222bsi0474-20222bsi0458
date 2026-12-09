"""Executa todas as 8 etapas do Trabalho Prático (Tema A) de forma 100% offline.

Regenera todas as tabelas (CSV) e figuras (PNG) em results/ exclusivamente a
partir dos dados congelados em data/raw/, data/ibge_es_municipios.csv,
data/conferencia/canal2_manual.csv e data/MANIFEST.txt, sem acessar a internet.

Uso:
    python run_all.py
"""

# [IA] Gemini (Antigravity) – 08/12/2026 – script orquestrador run_all.py para regenerar as Etapas 1 a 8 offline
from __future__ import annotations

import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import etapa1, etapa2, etapa3, etapa4, etapa5, etapa6, etapa7, etapa8

ETAPAS = (
    ("Etapa 1", etapa1.main),
    ("Etapa 2", etapa2.main),
    ("Etapa 3", etapa3.main),
    ("Etapa 4", etapa4.main),
    ("Etapa 5", etapa5.main),
    ("Etapa 6", etapa6.main),
    ("Etapa 7", etapa7.main),
    ("Etapa 8", etapa8.main),
)


def main() -> None:
    inicio_total = time.perf_counter()
    print("=" * 72)
    print("Vigilância em Estados – Execução completa offline (Etapas 1 a 8)")
    print("=" * 72)

    tempos = []
    for nome, executar in ETAPAS:
        print(f"\n>>> Iniciando {nome}...")
        t0 = time.perf_counter()
        executar()
        dt = time.perf_counter() - t0
        tempos.append((nome, dt))
        print(f"<<< {nome} concluída em {dt:.2f} s")

    total = time.perf_counter() - inicio_total
    print("\n" + "=" * 72)
    print("Resumo de execução (todas as verificações obrigatórias passaram):")
    for nome, dt in tempos:
        print(f"  {nome}: {dt:6.2f} s")
    print(f"  Tempo total: {total:.2f} s")
    print("=" * 72)


if __name__ == "__main__":
    main()
# [/IA]
