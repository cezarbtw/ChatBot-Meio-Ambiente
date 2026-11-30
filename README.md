# EcoMonitor IA — Classificação de Notícias Ambientais, Protocolos de Rede & ChatBot

Plataforma full-stack para monitoramento contínuo de notícias e postagens ambientais na internet, inspeção real de protocolos de rede/TLS, classificação automática (**Boa**, **Ruim** ou **Irrelevante**) com **BERT + MLP**, curadoria humana (*Active Learning*), dashboard analítico interativo e assistente conversacional (**ChatBot IA**).

---

## Sumário

- [Relação com o Projeto Acadêmico (APS)](#relação-com-o-projeto-acadêmico-aps)
- [Arquitetura do Sistema](#arquitetura-do-sistema)
- [Resultados e Métricas do Modelo](#resultados-e-métricas-do-modelo)
- [Estrutura de Diretórios](#estrutura-de-diretórios)
- [Como Executar com Docker (`docker compose`)](#como-executar-com-docker-docker-compose)
- [Como Executar Localmente (Backend + Frontend)](#como-executar-localmente-backend--frontend)
- [Treinamento, Benchmark e Coleta via CLI](#treinamento-benchmark-e-coleta-via-cli)
- [API REST e ChatBot IA](#api-rest-e-chatbot-ia)
- [Interface Web (`EcoMonitor IA`)](#interface-web-ecomonitor-ia)
- [Testes Automatizados e CI/CD](#testes-automatizados-e-cicd)
- [Mapa de Evolução por Issues (#1 a #10)](#mapa-de-evolução-por-issues-1-a-10)

---

## Relação com o Projeto Acadêmico (APS)

Este repositório evolui o trabalho acadêmico:

> **"Desenvolvimento de uma ferramenta usando Inteligência Artificial para verificar assuntos ambientais nas redes sociais identificando protocolos de rede no tráfego"**
> Universidade Paulista (UNIP) — Campus Goiânia-Flamboyant · Ciência da Computação · 2025
> Autores: **Abraão Cezar Inácio Leopoldino**, **Gabriel Oliveira do Nascimento** e **Maria Luiza Marinho Melo**

Na versão acadêmica inicial, o sistema possuía scripts monolíticos (`TreinarMLP.py` e `ClassificarMLP.py`) e apresentava quatro limitações documentadas na Seção 4 do relatório original. Cada limitação foi resolvida diretamente nesta arquitetura modular:

| Limitação no Relatório Original | Evolução Implementada neste Repositório |
| :--- | :--- |
| **Polarização `Boa -> Ruim` (~10%) e termos neutros ambíguos** (`"aquecimento"`, `"temperatura"`) | Base expandida e higienizada (`511` linhas balanceadas), padronização com `StandardScaler`, validação cruzada estratificada (5-fold), calibração probabilística e detecção automática de ambiguidade (`is_ambiguous`), reduzindo `Boa -> Ruim` para **5,71%** no holdout (`90,29%` de acurácia). |
| **Descarte de ~15% das notícias sem `/YYYY/MM/DD/` na URL e dependência única do G1** | Coleta multi-fonte (`g1`, `agencia_brasil`, `oeco`, `mongabay`, `mastodon`, `reddit`) e extrator de datas em cascata (JSON-LD, OpenGraph, meta tags, RFC-2822 RSS, padrão de URL e expressões relativas PT-BR como `"Hoje"`, `"Ontem"`, `"Há X dias"`). |
| **Identificação ingênua de protocolo via `link.split(':')[0]`** | `NetworkInspector` real inspecionando resolução DNS, conexão TCP, versão TLS, negociação ALPN (`h2` vs `http/1.1`), cipher suite, certificado X.509, cadeias de redirecionamento e latências (DNS/TLS/TTFB), além de captura opcional via `tshark`/`scapy`. |
| **Visualizações estáticas no terminal e ausência de histórico/API** | Persistência em SQLite/SQLAlchemy com deduplicação por URL canônica e SHA-256, backend REST FastAPI (`/docs`), dashboard interativo React + TypeScript + Tailwind + Recharts, ChatBot IA, CI no GitHub Actions e Docker Compose. |

---

## Arquitetura do Sistema

```mermaid
flowchart LR
    Sources["Fontes Públicas\nG1 · Agência Brasil · ((o))eco · Mongabay\nMastodon · Reddit"] --> Collectors["Coletores Multi-Fonte\n+ Parser de Datas em Cascata"]
    Collectors --> Net["NetworkInspector\nDNS · TCP · TLS/ALPN · X.509 · HTTP"]
    Collectors --> NLP["Motor PLN\nBERTimbau (neuralmind) + StandardScaler + MLP"]
    Net --> Storage[("SQLite / SQLAlchemy\nDeduplicação URL + SHA-256\nCuradoria & Séries Diárias")]
    NLP --> Storage
    Storage --> API["Backend REST FastAPI\n/api/classify · /api/collect · /api/news\n/api/analytics · /api/chat · /docs"]
    API --> Chatbot["ChatBotService\nNLU Local PT-BR + RAG/LLM Opcional"]
    Chatbot --> API
    API --> UI["Frontend Web\nReact 18 + TypeScript + Vite + Recharts\n(Nginx Proxy no Docker)"]
```

---

## Resultados e Métricas do Modelo

- **Base rotulada (`noticias_classificadas.csv`)**: `511` registros balanceados (**171** `Boa`, **170** `Ruim`, **170** `Irrelevante`), com divisão estratificada `408` treino / `103` teste (`20%`).
- **Classificador ativo (`artifacts/metrics_report.json`)**:
  - Embeddings: `neuralmind/bert-large-portuguese-cased` (`pooling="cls"`, `max_length=256`) + `StandardScaler + MLPClassifier`
  - **Holdout**: Acurácia **90,29%** (`0.9029`), F1-Macro **90,31%** (`0.9031`), Log-Loss **0.3311**
  - **Polarização `Boa -> Ruim`**: `2` casos em `35` (**5,71%**)
  - **Validação Cruzada Estratificada (5-fold)**: Acurácia **86,90% ± 5,36%** · F1-Macro **86,86% ± 5,42%**
- **Benchmark comparativo (`artifacts/benchmark_report.json`)**:
  - `26` configurações avaliadas entre baselines TF-IDF (`MLP`, `DecisionTree`, `RandomForest`, `AdaBoost`, `KNN`, `LogisticRegression`, `SVM`, `GaussianNB`, `LDA`, `QDA`) e embeddings Transformer (`[CLS]` vs masked `mean`, com/sem `StandardScaler`), com destaque no CV para `bert-large-portuguese-cased[mean,scaler]+svc` (CV F1-Macro `0.8740 ± 0.0309`, holdout `87,38%`).

---

## Estrutura de Diretórios

```text
ChatBot-Meio-Ambiente/
├── .github/workflows/ci.yml      # Pipeline GitHub Actions (backend, frontend e docker)
├── Dockerfile                    # Imagem Python 3.11 + PyTorch CPU + FastAPI
├── docker-compose.yml            # Orquestração backend + frontend + volumes persistentes
├── .env.example                  # Exemplo de variáveis de ambiente
├── artifacts/                    # Modelos treinados (.pkl), métricas e benchmark JSON
├── frontend/                     # Aplicação Web React + TypeScript + Vite + Tailwind
│   ├── Dockerfile                # Multi-stage Node 20 -> Nginx 1.27 Alpine
│   ├── nginx.conf                # Proxy reverso /api/ e /docs -> backend:8000
│   ├── eslint.config.js          # Configuração ESLint 9 + TypeScript + React Hooks
│   └── src/
│       ├── api/client.ts         # Cliente HTTP tipado para a API FastAPI
│       ├── components/           # LabelBadge, HighlightKeywords e testes
│       └── views/                # DashboardView, ClassifierView, FeedView, ChatView
├── scripts/
│   ├── validate_dataset.py       # Auditoria e saneamento do CSV rotulado
│   ├── benchmark_models.py       # CLI do benchmark unificado de modelos
│   ├── monitor_pipeline.py       # Pipeline agendado/incremental para SQLite
│   └── run_api.py                # CLI para subir o servidor Uvicorn
├── src/
│   ├── config.py                 # Caminhos, rótulos e hiperparâmetros padrão
│   ├── api/                      # Backend REST FastAPI, OpenAPI, CORS, extrator de URL
│   ├── chatbot/                  # Motor NLU determinístico PT-BR + conector RAG/LLM
│   ├── collectors/               # G1, Agência Brasil, ((o))eco, Mongabay, Mastodon, Reddit
│   ├── network/                  # NetworkInspector (DNS/TCP/TLS/ALPN) e captura opcional
│   ├── nlp/                      # Pré-processamento, dataset, embedder, classificador, benchmark
│   ├── pipeline/                 # Orquestração de ciclos de monitoramento e deduplicação
│   └── storage/                  # SQLAlchemy ORM, deduplicação URL/hash e consultas analíticas
├── tests/                        # Suíte de 46+ testes unitários e API offline (pytest)
├── noticias_classificadas.csv    # Base rotulada validada
├── TreinarMLP.py                 # Entrypoint de treinamento e relatório de métricas
├── ClassificarMLP.py             # Entrypoint CLI de coleta, telemetria e classificação
└── trabalho.py                   # Entrypoint do benchmark comparativo
```

---

## Como Executar com Docker (`docker compose`)

Pré-requisitos: Docker Engine e Docker Compose v2 (`docker compose`).

1. *(Opcional)* Copie `.env.example` para `.env` caso queira habilitar o conector LLM/RAG do ChatBot:

```bash
cp .env.example .env
```

2. Suba os serviços com build completo:

```bash
docker compose up --build
```

3. Acesse no navegador:
   - **Frontend Web (`EcoMonitor IA`)**: `http://localhost:3000` (o Nginx faz proxy automático de `/api/` para o container `backend:8000`)
   - **API FastAPI / Swagger OpenAPI**: `http://localhost:8000/docs`
   - **Healthcheck da API**: `http://localhost:8000/api/health`

4. **Persistência de Dados e Cache**:
   - Volume `sqlite_data` → `/app/data` (preserva o banco `monitor_ambiental.db` e revisões humanas entre reinicializações).
   - Volume `hf_cache` → `/app/.cache/huggingface` (evita baixar novamente os pesos do `neuralmind/bert-large-portuguese-cased` após a primeira inicialização).

> **Observação da primeira execução**: na primeira inicialização sem cache prévio em `hf_cache`, o container `backend` baixa o encoder `neuralmind/bert-large-portuguese-cased` do HuggingFace Hub antes de marcar `/api/health` como saudável. O Nginx já inicia imediatamente em paralelo e o status no cabeçalho alterna automaticamente para **API + Modelo Online** ao término do carregamento.

---

## Como Executar Localmente (Backend + Frontend)

### Backend Python (requer Python >= 3.8)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
python scripts/run_api.py --host 127.0.0.1 --port 8000
```

### Frontend Web (requer Node.js >= 20)

Em outro terminal:

```bash
cd frontend
npm install
npm run dev
```

Acesse `http://localhost:5173` (proxy do Vite encaminha `/api/*` automaticamente para `http://127.0.0.1:8000`).

---

## Treinamento, Benchmark e Coleta via CLI

```bash
# 1. Validar integridade do dataset (ou corrigir espaços/duplicatas com --fix)
python scripts/validate_dataset.py
python scripts/validate_dataset.py --fix

# 2. Executar benchmark comparativo (TF-IDF + BERT embeddings + fine-tuning)
python trabalho.py --no-plot
python trabalho.py --include-embeddings --no-plot

# 3. Treinar o classificador MLP/SVC/LogReg com CV estratificada e gerar métricas JSON
python TreinarMLP.py --no-plot
python TreinarMLP.py --pooling mean --classifier svc --max-length 256 --no-plot

# 4. Coletar notícias/redes sociais, inspecionar TLS/HTTP e salvar no SQLite
python ClassificarMLP.py --source all --limit 5 --save-db --export-telemetry artifacts/network_telemetry.json --no-plot

# 5. Rodar pipeline incremental agendado no SQLite
python scripts/monitor_pipeline.py --once --source all --limit 10 --stats
```

---

## API REST e ChatBot IA

Documentação interativa disponível em `/docs` (Swagger) e `/redoc`.

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Status da API, modelo carregado e total de registros no SQLite. |
| `POST` | `/api/classify` | Classifica título + texto manual ou extrai conteúdo/telemetria de uma URL (`save_to_db` opcional). |
| `POST` | `/api/collect` | Executa coleta sob demanda nas fontes solicitadas (`g1`, `agencia_brasil`, `oeco`, `mongabay`, `mastodon`, `reddit`) e persiste no SQLite. |
| `GET` | `/api/news` | Lista paginada com filtros (`label`, `source`, `source_type`, `date_from`, `date_to`, `protocol`, `q`, `ambiguous_only`). |
| `GET` | `/api/news/{id}` | Detalhes completos de um item, palavras-chave e telemetria de rede. |
| `GET` | `/api/news/export` | Exportação CSV UTF-8 respeitando os filtros aplicados. |
| `PATCH` | `/api/news/{id}/label` | Curadoria humana do rótulo (*Active Learning*) com histórico de revisões. |
| `GET` | `/api/analytics` | Agregações para o dashboard: séries diárias, palavras-chave, estatísticas HTTP/TLS/ALPN e métricas do modelo. |
| `POST` | `/api/chat` | Assistente conversacional em **modo local** (NLU determinístico PT-BR + SQLite + classificador) ou **RAG + LLM opcional** via `CHATBOT_LLM_API_KEY`. |

---

## Interface Web (`EcoMonitor IA`)

A interface em React + TypeScript + Tailwind CSS possui 4 visões integradas na barra de navegação superior:

1. **Dashboard Analítico**:
   - Cartões KPI (total monitorado, distribuição por `Boa` / `Ruim` / `Irrelevante`, itens ambíguos e acurácia do modelo).
   - Gráfico de ocorrência diária por categoria (`Recharts` `BarChart`) equivalente dinâmico à Figura 3 do relatório acadêmico.
   - Distribuição percentual de palavras-chave (`incêndios`, `desmatamento`, `aquecimento`, `temperatura`, `poluição`) equivalente dinâmico à Figura 2.
   - Painel de protocolos de rede observados (versões TLS, negociação ALPN `h2` vs `http/1.1`, latência média DNS/TLS/TTFB e status HTTP).
2. **Classificador IA**:
   - Alternância por abas entre **Texto Manual** (título + corpo/resumo) e **Analisar URL** (extração HTML + inspeção DNS/TLS/HTTP ao vivo).
   - Exibe classe prevista, barras de probabilidade por categoria, alerta visual quando `is_ambiguous` é verdadeiro, palavras-chave destacadas no texto e opção para salvar diretamente no SQLite.
3. **Feed & Curadoria**:
   - Gatilho **Coletar Agora**, filtros combináveis por classe/fonte/protocolo/texto/ambiguidade, paginação, modal/cartão de telemetria de rede, correção humana de rótulo (*Active Learning*) e download direto em CSV.
4. **ChatBot Ambiental**:
   - Conversa em linguagem natural sobre tendências do acervo, casos ambíguos, estatísticas de protocolos, desempenho do modelo e classificação inline (`"Classifique: ..."`), com botões de sugestão rápida e citações clicáveis para abrir o item no Feed.

*(Para gerar capturas locais das 4 abas em ambiente gráfico, execute via Docker em `http://localhost:3000` ou Vite em `http://localhost:5173` e navegue entre `Dashboard Analítico`, `Classificador IA`, `Feed & Curadoria` e `ChatBot Ambiental`.)*

---

## Testes Automatizados e CI/CD

Toda a suíte de validação local e no GitHub Actions roda **100% offline** (sem acesso à rede ou download de modelos pesados):

```bash
# Backend: lint Ruff, integridade do CSV e testes Pytest
python -m ruff check .
python scripts/validate_dataset.py
python -m pytest

# Frontend: checagem TypeScript, ESLint, Vitest e build Vite
cd frontend
npm run typecheck
npm run lint
npm test
npm run build

# Docker: validar docker-compose.yml e build das imagens
docker compose config -q
docker compose build
```

O workflow [ci.yml](.github/workflows/ci.yml) executa automaticamente três jobs em pushes e Pull Requests:
- **Backend (`ubuntu-latest`, Python 3.11)**: `ruff check .`, `validate_dataset.py` e `pytest` (com PyTorch CPU).
- **Frontend (`ubuntu-latest`, Node 20)**: `npm run typecheck`, `npm run lint`, `npm test` e `npm run build`.
- **Docker (`ubuntu-latest`)**: `docker compose config -q` e `docker compose build`.

---

## Mapa de Evolução por Issues (#1 a #10)

| Issue | Título | Escopo Principal | PR de Referência |
| :--- | :--- | :--- | :--- |
| **#1** | `[Setup & Bugs] Saneamento do projeto, dataset e correção de bugs críticos no pipeline` | Limpeza do CSV (`511` linhas), correção de regex em `clean_text`, remoção de artefato pesado, modularização inicial em `src/`. | PR #11 |
| **#2** | `[IA/PLN] Evolução do pipeline de treinamento e calibração de confiança do classificador` | CV estratificada 5-fold, `[CLS]` vs `mean`, `StandardScaler`, calibração/ambiguidade e `src/nlp/benchmark.py`. | PR #12 |
| **#3** | `[Coleta] Coletores multi-fonte para portais ambientais e redes sociais` | Coletores G1, Agência Brasil, ((o))eco, Mongabay, Mastodon e Reddit + parser de datas em cascata. | PR #13 |
| **#4** | `[Rede] Inspetor real de protocolos de rede e telemetria de tráfego` | `NetworkInspector` (DNS, TCP, TLS/ALPN, X.509, redirects, latências) e captura opcional `tshark`/`scapy`. | PR #14 |
| **#5** | `[Dados] Persistência em banco SQLite e pipeline de monitoramento agendado` | SQLAlchemy ORM, deduplicação URL/SHA-256, `NewsRepository` e `monitor_pipeline.py`. | PR #15 |
| **#6** | `[Backend] API REST em FastAPI para classificação, coleta, analytics e curadoria` | Servidor FastAPI, `lifespan`, CORS, extrator de URL, endpoints REST e OpenAPI `/docs`. | PR #16 |
| **#7** | `[Frontend] Interface Web no navegador em React + TypeScript + Vite` | SPA `EcoMonitor IA` (`Dashboard Analítico`, `Classificador IA`, `Feed & Curadoria`). | PR #17 |
| **#8** | `[ChatBot] Assistente conversacional ambiental integrado ao frontend e backend` | Motor `src/chatbot/` (NLU PT-BR + RAG/LLM opcional), `POST /api/chat` e `ChatView`. | PR #18 |
| **#9** | `[Qualidade] Suíte de testes automatizados (pytest + Vitest) e CI no GitHub Actions` | Configuração Ruff/ESLint, testes de extrator e componentes React, CI offline no GitHub Actions e compatibilidade Pydantic v2 / sklearn 1.8. | PR #19 |
| **#10** | `[Deploy & Docs] Dockerização (backend + frontend) e documentação completa` | `Dockerfile` backend/frontend, Nginx reverse proxy, `docker-compose.yml` com volumes persistentes e este `README.md`. | Branch `feat/issue-10-docker-docs` |
