# Copiloto Técnico de Bancada com IA (RAG)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Google GenAI](https://img.shields.io/badge/Google_GenAI-SDK-4285F4?logo=google&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vector_Search-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Status-Validado-success)

Assistente técnico de linha de comando baseado em **RAG (Retrieval-Augmented Generation)** para consulta rápida, auditável e livre de alucinações em manuais industriais e datasheets, validado com a documentação oficial do inversor de frequência **WEG CFW300**.

---

## Motivação e Problema

Em bancadas de laboratório e ambientes industriais, estudantes e técnicos frequentemente perdem tempo buscando pinagem, limites elétricos, códigos de falha e parâmetros de configuração em manuais extensos. Por outro lado, modelos de linguagem (LLMs) genéricos sem aterramento documental tendem a "alucinar" valores de tensão, corrente ou registradores inexistentes — o que representa risco físico e operacional em sistemas eletroeletrônicos.

Este projeto resolve esse gargalo combinando busca semântica local leve com inferência restrita aos trechos recuperados do PDF oficial.

---

## Arquitetura do Sistema

O pipeline foi projetado para rodar em máquinas modestas, sem depender de GPUs dedicadas ou bancos de dados vetoriais pesados:

1. **Ingestão e Fatiamento (`PyPDF`):** Extrai o texto página a página de `manual.pdf` e aplica janela deslizante (*chunks* de 1.000 caracteres com sobreposição de 200 caracteres), preservando o número exato da página de origem.
2. **Indexação e Busca Vetorial Local (`NumPy` + `gemini-embedding-001`):** Converte os trechos em vetores normalizados (norma L2) e salva a matriz comprimida em disco (`indice_vetorial.npz` + `chunks.json`). A consulta calcula o produto escalar (similaridade de cosseno) em menos de 1 ms para recuperar os 4 trechos mais relevantes.
3. **Inferência Segura e Tolerante a Falhas (`Google GenAI SDK`):**
   * **Aterramento estrito (`temperature=0.1`):** O modelo responde exclusivamente com base nos trechos fornecidos, citando obrigatoriamente a fonte (`[Página X]`), e recusa inventar dados ausentes no manual.
   * **Saída limpa no terminal:** Formatação otimizada para console, substituindo sintaxe LaTeX por texto plano (`>=`, `<=`).
   * **Alta disponibilidade:** *Timeout* de 15 segundos por requisição e rotação automática (*fallback*) entre `gemini-3.6-flash`, `gemini-3.5-flash-lite` e `gemini-3.8-flash`.

---

## Estrutura do Repositório

```text
copiloto-manuais-rag/
├── copiloto.py            # Script principal (ingestão, indexação, busca e chat CLI)
├── manual.pdf             # Manual técnico de referência (ex.: WEG CFW300)
├── chunks.json            # Blocos de texto extraídos com metadados de página
├── requirements.txt       # Dependências do projeto
├── .gitignore             # Proteção contra versionamento de chaves (.env) e cache
├── indice_vetorial.npz    # Matriz NumPy de embeddings (gerada localmente na 1ª execução)
└── .env                   # Variável GEMINI_API_KEY (não versionado)
```

---

## Como Executar

### 1. Pré-requisitos
* Python 3.10 ou superior
* Chave de API gratuita gerada no [Google AI Studio](https://aistudio.google.com/apikey)

### 2. Instalação e Configuração

**No Windows (PowerShell):**
```powershell
git clone [https://github.com/SnOwTaG/copiloto-manuais-rag.git](https://github.com/SnOwTaG/copiloto-manuais-rag.git)
cd copiloto-manuais-rag
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Set-Content -Path .env -Value "GEMINI_API_KEY=SUA_CHAVE_AQUI" -Encoding ASCII
python copiloto.py
```

**No Linux / GitHub Codespaces (Bash):**
```bash
git clone [https://github.com/SnOwTaG/copiloto-manuais-rag.git](https://github.com/SnOwTaG/copiloto-manuais-rag.git)
cd copiloto-manuais-rag
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo 'GEMINI_API_KEY=SUA_CHAVE_AQUI' > .env
python copiloto.py
```

### 3. Comandos no Chat Interativo
* Digite qualquer dúvida técnica sobre o equipamento para obter a resposta com a página de referência.
* `limpar` — Limpa o histórico do console mantendo o índice carregado em memória.
* `sair` — Encerra o assistente.

---

## Exemplos de Validação (WEG CFW300)

* **Consulta de especificação elétrica:**
  * *Pergunta:* `"Quais são os limites elétricos das entradas digitais e da saída a relé?"`
  * *Comportamento:* Recupera os valores nominais exatos (ex.: DI1–DI4 até 30 Vcc / 11 mA; relé até 250 Vca / 0,5 A) acompanhados da citação `[Página 2]`.
* **Teste Anti-Alucinação:**
  * *Pergunta:* `"Como configurar o Wi-Fi nativo do inversor?"`
  * *Comportamento:* O sistema identifica que o recurso não consta nos trechos recuperados e informa explicitamente que o manual não contém essa informação.

---

## Próximos Passos

* [ ] Adicionar interface web em **Streamlit** para upload dinâmico de múltiplos datasheets e manuais em bancada.
* [ ] Implementar suporte a **SLMs locais (Ollama)** para operação 100% offline em ambientes industriais sem acesso à internet.

---

## Autor

**Wallace Henrique** — Graduando em Engenharia Mecatrônica pelo Instituto Federal de Santa Catarina (IFSC).
