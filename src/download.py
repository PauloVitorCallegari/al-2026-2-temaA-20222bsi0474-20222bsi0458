# [IA] Gemini – 2026-11-29 – Script de download e congelamento dos dados do InfoDengue e IBGE com manifesto SHA-256
"""Download e congelamento unico dos dados brutos (InfoDengue 2015-2025 e IBGE).

Uso:
    python src/download.py
    python src/download.py --por-ano   # caso a API limite respostas multi-ano
    python src/download.py --force     # apenas se precisar refazer o congelamento
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

IBGE_MUNICIPIOS_ES_URL = (
    "https://servicodados.ibge.gov.br/api/v1/localidades/estados/32/municipios"
)
IBGE_POP_2022_URL = (
    "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/"
    "variaveis/93?localidades=N6[all]"
)
INFODENGUE_URL = (
    "https://info.dengue.mat.br/api/alertcity"
    "?geocode={geocode}&disease=dengue&format=csv"
    "&ew_start=1&ew_end=53&ey_start={ey_start}&ey_end={ey_end}"
)

ANO_INICIO = 2015
ANO_FIM = 2025
PAUSA_SEGUNDOS = 1.0
MAX_TENTATIVAS = 3
TIMEOUT_SEGUNDOS = 60

RAIZ = Path(__file__).resolve().parent.parent
DATA_DIR = RAIZ / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "MANIFEST.txt"
IBGE_CSV_PATH = DATA_DIR / "ibge_es_municipios.csv"


def calcular_sha256(caminho: Path) -> str:
    """Calcula o hash SHA-256 hexadecimal do arquivo exato em disco."""
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()


def contar_linhas(caminho: Path) -> int:
    """Conta o numero exato de linhas do arquivo (incluindo cabecalho)."""
    with caminho.open("rb") as f:
        return sum(1 for _ in f)


def requisitar_com_retentativa(session: requests.Session, url: str) -> requests.Response:
    """Executa GET com retentativas e backoff exponencial em erros transitorios."""
    ultimo_erro: Exception | None = None
    for tentativa in range(1, MAX_TENTATIVAS + 1):
        try:
            resp = session.get(url, timeout=TIMEOUT_SEGUNDOS)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            ultimo_erro = exc
            if tentativa < MAX_TENTATIVAS:
                espera = 2 ** tentativa
                print(
                    f"  [aviso] tentativa {tentativa}/{MAX_TENTATIVAS} falhou ({exc}); "
                    f"aguardando {espera}s...",
                    file=sys.stderr,
                )
                time.sleep(espera)
    raise RuntimeError(f"Falha ao baixar {url}: {ultimo_erro}") from ultimo_erro


def baixar_municipios_e_populacao_ibge(
    session: requests.Session,
) -> list[dict[str, str | int]]:
    """Baixa os 78 municipios do ES e a populacao do Censo 2022 (IBGE)."""
    print("Baixando lista dos 78 municipios do ES (IBGE)...")
    resp_mun = requisitar_com_retentativa(session, IBGE_MUNICIPIOS_ES_URL)
    municipios_json = resp_mun.json()
    time.sleep(PAUSA_SEGUNDOS)

    print("Baixando populacao do Censo 2022 (IBGE tabela 4714 / var 93)...")
    resp_pop = requisitar_com_retentativa(session, IBGE_POP_2022_URL)
    pop_json = resp_pop.json()
    time.sleep(PAUSA_SEGUNDOS)

    pop_por_codigo: dict[str, int] = {}
    for serie in pop_json[0]["resultados"][0]["series"]:
        codigo = str(serie["localidade"]["id"])
        if codigo.startswith("32"):
            valor = serie["serie"].get("2022")
            if valor is not None and str(valor).isdigit():
                pop_por_codigo[codigo] = int(valor)

    registros: list[dict[str, str | int]] = []
    for item in municipios_json:
        codigo = str(item["id"])
        nome = str(item["nome"])
        registros.append(
            {
                "geocode": codigo,
                "nome": nome,
                "populacao_2022": pop_por_codigo.get(codigo, -1),
            }
        )

    registros.sort(key=lambda r: str(r["geocode"]))
    if len(registros) != 78:
        raise RuntimeError(f"Esperados 78 municipios no ES, obtidos {len(registros)}.")

    faltantes_pop = [r["geocode"] for r in registros if r["populacao_2022"] == -1]
    if faltantes_pop:
        print(
            f"  [aviso] populacao 2022 nao encontrada para: {faltantes_pop}",
            file=sys.stderr,
        )

    with IBGE_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["geocode", "nome", "populacao_2022"])
        writer.writeheader()
        writer.writerows(registros)

    return registros


def baixar_infodengue_municipio(
    session: requests.Session,
    geocode: str,
    por_ano: bool = False,
) -> tuple[bytes, str]:
    """Baixa o CSV do InfoDengue (2015-2025) para um municipio.

    Retorna (bytes_csv, url_registrada_no_manifesto).
    """
    url_completa = INFODENGUE_URL.format(
        geocode=geocode, ey_start=ANO_INICIO, ey_end=ANO_FIM
    )

    if not por_ano:
        try:
            resp = requisitar_com_retentativa(session, url_completa)
            conteudo = resp.content
            # Confere se e CSV valido e nao parece truncado em um unico ano
            df = pd.read_csv(io.BytesIO(conteudo))
            if not df.empty and "SE" in df.columns:
                se_min = int(df["SE"].min()) // 100
                se_max = int(df["SE"].max()) // 100
                if se_max >= ANO_FIM - 1 or len(df) >= 400:
                    return conteudo, url_completa
                print(
                    f"  [aviso] {geocode}: faixa {se_min}-{se_max} ({len(df)} linhas); "
                    "tentando consulta ano a ano...",
                    file=sys.stderr,
                )
            elif not df.empty:
                return conteudo, url_completa
        except Exception as exc:
            print(
                f"  [aviso] {geocode}: consulta completa falhou ({exc}); "
                "tentando ano a ano...",
                file=sys.stderr,
            )

    # Fallback: uma consulta por ano e concatenacao
    partes: list[pd.DataFrame] = []
    for ano in range(ANO_INICIO, ANO_FIM + 1):
        url_ano = INFODENGUE_URL.format(geocode=geocode, ey_start=ano, ey_end=ano)
        resp = requisitar_com_retentativa(session, url_ano)
        if resp.content.strip():
            df_ano = pd.read_csv(io.BytesIO(resp.content))
            if not df_ano.empty:
                partes.append(df_ano)
        time.sleep(PAUSA_SEGUNDOS)

    if not partes:
        raise RuntimeError(f"Nenhum dado retornado pelo InfoDengue para {geocode}.")

    df_total = pd.concat(partes, ignore_index=True)
    csv_bytes = df_total.to_csv(index=False).encode("utf-8")
    url_manifesto = (
        f"{url_completa} (obtido por consultas anuais {ANO_INICIO}-{ANO_FIM})"
    )
    return csv_bytes, url_manifesto


def gravar_manifesto(
    timestamp_iso: str,
    entradas: list[dict[str, str | int]],
) -> None:
    """Escreve data/MANIFEST.txt em formato TSV com cabecalho de metadados."""
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
        f.write(f"# Download congelado em: {timestamp_iso}\n")
        f.write(f"# Periodo InfoDengue: {ANO_INICIO}-{ANO_FIM} (SE 1-53, dengue)\n")
        f.write("# Formato: arquivo<TAB>linhas<TAB>sha256<TAB>url\n")
        writer = csv.DictWriter(
            f,
            fieldnames=["arquivo", "linhas", "sha256", "url"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(entradas)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa e congela os dados brutos do InfoDengue (ES) e IBGE."
    )
    parser.add_argument(
        "--por-ano",
        action="store_true",
        help="Forca consultas separadas ano a ano na API do InfoDengue.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Permite sobrescrever um congelamento ja existente.",
    )
    args = parser.parse_args()

    if MANIFEST_PATH.exists() and not args.force:
        print(
            f"ERRO: {MANIFEST_PATH} ja existe (dados ja congelados).\n"
            "Pela Secao 5 do enunciado, o download deve ser feito uma unica vez.\n"
            "Use --force apenas se realmente desejar refazer o congelamento.",
            file=sys.stderr,
        )
        sys.exit(1)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    timestamp_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    session = requests.Session()
    session.headers.update(
        {"User-Agent": "Ifes-Serra-AlgebraLinear-2026-2-TemaA/1.0"}
    )

    entradas_manifesto: list[dict[str, str | int]] = []

    # 1. IBGE (lista de 78 municipios + populacao Censo 2022)
    municipios = baixar_municipios_e_populacao_ibge(session)
    entradas_manifesto.append(
        {
            "arquivo": IBGE_CSV_PATH.relative_to(RAIZ).as_posix(),
            "linhas": contar_linhas(IBGE_CSV_PATH),
            "sha256": calcular_sha256(IBGE_CSV_PATH),
            "url": f"{IBGE_MUNICIPIOS_ES_URL} + {IBGE_POP_2022_URL}",
        }
    )

    # 2. InfoDengue (78 municipios do ES)
    colunas_exibidas = False
    for idx, mun in enumerate(municipios, start=1):
        geocode = str(mun["geocode"])
        nome = str(mun["nome"])
        destino = RAW_DIR / f"{geocode}.csv"

        print(f"[{idx:02d}/78] Baixando {geocode} - {nome}...")
        csv_bytes, url_usada = baixar_infodengue_municipio(
            session, geocode=geocode, por_ano=args.por_ano
        )
        destino.write_bytes(csv_bytes)

        if not colunas_exibidas:
            amostra = pd.read_csv(destino, nrows=3)
            print(f"  Colunas detectadas no primeiro CSV: {list(amostra.columns)}")
            colunas_exibidas = True

        n_linhas = contar_linhas(destino)
        sha256 = calcular_sha256(destino)
        entradas_manifesto.append(
            {
                "arquivo": destino.relative_to(RAIZ).as_posix(),
                "linhas": n_linhas,
                "sha256": sha256,
                "url": url_usada,
            }
        )
        time.sleep(PAUSA_SEGUNDOS)

    gravar_manifesto(timestamp_iso, entradas_manifesto)
    print(f"\nConcluido! {len(entradas_manifesto)} arquivos registrados em {MANIFEST_PATH}.")


if __name__ == "__main__":
    main()
# [/IA]