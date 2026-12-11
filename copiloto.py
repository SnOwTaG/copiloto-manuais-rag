@'
import json
import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np
from pypdf import PdfReader

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
  print(
      "ERRO: Chave GEMINI_API_KEY não encontrada no ficheiro .env.",
      file=sys.stderr,
  )
  sys.exit(1)

try:
  client = genai.Client(
      http_options=types.HttpOptions(
          timeout=15_000,
          retry_options=types.HttpRetryOptions(attempts=1),
      )
  )
except Exception:
  client = genai.Client(http_options=types.HttpOptions(timeout=15_000))

PDF_PATH = "manual.pdf"
INDEX_PATH = "indice_vetorial.npz"
CHUNKS_PATH = "chunks.json"
MODELOS_DISPONIVEIS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]


def criar_indice():
  if not os.path.exists(PDF_PATH):
    print(
        f"ERRO: Ficheiro '{PDF_PATH}' não encontrado na pasta atual.",
        file=sys.stderr,
    )
    sys.exit(1)

  print(f"A ler '{PDF_PATH}' e a dividir páginas em blocos...", flush=True)
  reader = PdfReader(PDF_PATH)
  chunks = []

  for num_pag, pagina in enumerate(reader.pages, start=1):
    texto = pagina.extract_text() or ""
    inicio = 0
    while inicio < len(texto):
      trecho = texto[inicio : inicio + 1000].strip()
      if len(trecho) > 50:
        chunks.append({"pagina": num_pag, "texto": trecho})
      inicio += 800

  if not chunks:
    print(
        "ERRO: Nenhum texto extraído. Verifica se o PDF não é apenas imagem"
        " digitalizada.",
        file=sys.stderr,
    )
    sys.exit(1)

  print(f"A gerar embeddings para {len(chunks)} trechos...", flush=True)
  vetores = []
  tamanho_lote = 50

  for i in range(0, len(chunks), tamanho_lote):
    lote = [c["texto"] for c in chunks[i : i + tamanho_lote]]
    resp = client.models.embed_content(
        model="gemini-embedding-001", contents=lote
    )
    for emb in resp.embeddings:
      vetores.append(emb.values)

  matriz = np.array(vetores, dtype=np.float32)
  normas = np.linalg.norm(matriz, axis=1, keepdims=True)
  matriz = matriz / np.maximum(normas, 1e-10)

  np.savez_compressed(INDEX_PATH, vetores=matriz)
  with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

  print("Índice vetorial guardado com sucesso!\n", flush=True)
  return matriz, chunks


def carregar_ou_criar():
  if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
    print("A carregar índice vetorial existente...", flush=True)
    matriz = np.load(INDEX_PATH)["vetores"]
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
      chunks = json.load(f)
    return matriz, chunks
  return criar_indice()


def consultar(pergunta, matriz, chunks):
  print("[1/2] A procurar trechos relevantes no manual...", flush=True)
  q_resp = client.models.embed_content(
      model="gemini-embedding-001", contents=pergunta
  )
  q_vec = np.array(q_resp.embeddings[0].values, dtype=np.float32)
  q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-10)

  scores = matriz @ q_vec
  top_indices = np.argsort(scores)[::-1][:4]

  contexto = "\n\n---\n\n".join(
      f"[Página {chunks[idx]['pagina']}]\n{chunks[idx]['texto']}"
      for idx in top_indices
  )

  config = types.GenerateContentConfig(
      system_instruction=(
          "És um assistente técnico de bancada de Engenharia Mecatrônica."
          " Responde em português usando EXCLUSIVAMENTE os trechos do manual"
          " fornecidos. Cita sempre a página exata (ex: [Página 12]). Se a"
          " informação não constar nos trechos, indica claramente que o"
          " manual não informa esse dado. Não uses formatação LaTeX (como $"
          " ou \\geq); escreve símbolos matemáticos em texto simples (ex:"
          " >=, <=)."
      ),
      temperature=0.1,
  )

  ultimo_erro = None
  for modelo in MODELOS_DISPONIVEIS:
    try:
      print(f"[2/2] A gerar resposta com {modelo}...", flush=True)
      resposta = client.models.generate_content(
          model=modelo,
          contents=f"TRECHOS DO MANUAL:\n{contexto}\n\nPERGUNTA: {pergunta}",
          config=config,
      )
      paginas = sorted(list({chunks[idx]["pagina"] for idx in top_indices}))
      return resposta.text, paginas
    except Exception as e:
      ultimo_erro = e
      print(
          f"Aviso: {modelo} ocupado ou lento, a alternar para o próximo...",
          flush=True,
      )
      continue

  raise RuntimeError(f"Todos os modelos falharam. Último erro: {ultimo_erro}")


if __name__ == "__main__":
  matriz, chunks = carregar_ou_criar()
  os.system("cls" if os.name == "nt" else "clear")
  print(
      "=== Copiloto Técnico RAG Pronto (escreve 'limpar' ou 'sair') ===",
      flush=True,
  )

  while True:
    pergunta = input("\nPergunta técnica: ").strip()
    if not pergunta or pergunta.lower() == "sair":
      break
    if pergunta.lower() == "limpar":
      os.system("cls" if os.name == "nt" else "clear")
      print("=== Copiloto Técnico RAG Pronto ===", flush=True)
      continue
    resposta, pags = consultar(pergunta, matriz, chunks)
    print(f"\nResposta:\n{resposta}")
    print(f"\n[Fontes recuperadas: páginas {pags}]")
'@ | Set-Content -Path copiloto.py -Encoding UTF8