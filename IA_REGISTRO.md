# Registro de Uso de Inteligência Artificial Generativa

Este arquivo documenta integralmente os prompts relevantes, resumos das respostas, datas e formas de verificação do uso de ferramentas de IA generativa neste projeto, em complemento ao **Apêndice A** do relatório.

---

## Registro 1 — Template do relatório no Google Docs
- **Data:** 24–25/11/2026
- **Ferramenta / Modelo:** Gemini (Antigravity)
- **Etapa / Seção:** Relatório (estrutura inicial / Seção 10)
- **Prompt relevante (texto integral):**
  > "Preciso de ajuda para fazer um trabalho de Algebra Linear que estou fazendo em dupla, por enquanto me ajude com o template do relatorio, preciso que deixe meu documento do google igual ao template fornecido para seguir as regras do trabalho"
  > (Complementos: envio das matrículas `20222bsi0474` e `20222bsi0458`, escolha da estrutura obrigatória da Seção 10 e escolha do município de Vitória.)
- **Resumo da resposta:** Configuração do Google Docs em A4 com margens ABNT/Ifes (3 cm / 2 cm), estilos Times New Roman 12 pt, estrutura obrigatória (pré-textuais, Seções 1–6, Referências e Apêndices A–C) e tabelas no padrão IBGE.
- **Decisão e verificação:** Aceito e revisado pela dupla comparando com `TemplateRelatorio.tex` e o enunciado oficial.

---

## Registro 2 — Planejamento da estrutura do repositório e base inicial
- **Data:** 26–29/11/2026
- **Ferramenta / Modelo:** Gemini (Antigravity)
- **Etapa / Seção:** Organização do repositório / Etapa 1 (Aquisição)
- **Prompt relevante (texto integral):**
  > "me fale como ficara a estrutura do projeto, quero fazer manualmente cada arquivo"
  > "onde baixar os dados?"
  > "certo, faça download.py"
  > "preciso que faça Base do repo (Dia 1): .gitignore, requirements.txt, esboço do README.md e IA_REGISTRO.md. e me fale o que preciso instalar"
- **Resumo da resposta:** Definição da árvore de pastas exigida pela Seção 11, indicação das URLs oficiais (API InfoDengue, API IBGE localidades e Censo 2022 tabela 4714/var 93, Sesa-ES), código de `src/download.py` com manifesto SHA-256 e arquivos base (`.gitignore`, `requirements.txt`, `README.md`, `IA_REGISTRO.md`).
- **Decisão e verificação:** `[Preencher após revisar/rodar: ex.: Aceito com revisão manual; testado na execução única de python src/download.py e conferência de data/MANIFEST.txt.]`

---

## Modelo para novos registros (copiar ao usar IA novamente)
- **Data:** DD/MM/2026
- **Ferramenta / Modelo:** [Nome e versão]
- **Etapa / Seção:** [Ex.: Etapa X / src/arquivo.py / Seção Y, pág. Z]
- **Prompt relevante:**
  > "[Colar prompt integral ou link compartilhado]"
- **Resumo da resposta:** [Resumo objetivo]
- **Decisão e verificação:** [Aceito / modificado / rejeitado + como foi verificado (pytest, cálculo manual, fonte original)]