"""Testes offline para extração de título, corpo, data e telemetria de URLs."""

from unittest.mock import MagicMock

import pytest
import requests

from src.api.extractor import (
    UrlExtractionError,
    extract_article_from_html,
    fetch_and_extract_url,
)
from src.network.models import NetworkTelemetry


def _dummy_telemetry(url: str = "https://portal.test/materia") -> NetworkTelemetry:
    return NetworkTelemetry(
        url=url,
        final_url=url,
        scheme="https",
        host="portal.test",
        port=443,
        http_version="HTTP/1.1",
        alpn_protocol="h2",
        tls_version="TLSv1.3",
        dns_ms=8.5,
        ttfb_ms=42.0,
        status_code=200,
    )


def test_extract_article_from_html_prefers_og_title_and_paragraphs():
    html = """
    <html lang="pt-BR">
      <head>
        <title>Título genérico da página</title>
        <meta property="og:title" content="Projeto restaura nascentes no Cerrado" />
        <meta property="og:description" content="Iniciativa envolve produtores locais." />
        <meta property="article:published_time" content="2026-11-26T14:30:00-03:00" />
      </head>
      <body>
        <nav>Menu irrelevante</nav>
        <article>
          <h1>Título secundário</h1>
          <p>Primeiro parágrafo detalha recuperação de matas ciliares locais.</p>
          <p>Segundo parágrafo explica monitoramento hídrico contínuo regional.</p>
        </article>
        <script>console.log("ignore me");</script>
      </body>
    </html>
    """
    article = extract_article_from_html(
        html=html,
        url="https://portal.test/cerrado",
        telemetry=_dummy_telemetry("https://portal.test/cerrado"),
        max_text_chars=500,
    )
    assert article.title == "Projeto restaura nascentes no Cerrado"
    assert "recuperação de matas ciliares" in article.text
    assert "monitoramento hídrico contínuo" in article.text
    assert "ignore me" not in article.text
    assert article.published_at == "2026-11-26T14:30:00-03:00"
    assert article.telemetry.alpn_protocol == "h2"


def test_extract_article_from_html_falls_back_to_h1_and_truncates():
    html = (
        "<html><body>"
        "<h1>Alerta sobre queimadas em área protegida</h1>"
        "<p>" + ("Texto longo sobre impacto ambiental na região. " * 20) + "</p>"
        "</body></html>"
    )
    article = extract_article_from_html(
        html=html,
        url="https://portal.test/2026/11/24/queimada",
        telemetry=_dummy_telemetry("https://portal.test/2026/11/24/queimada"),
        max_text_chars=120,
    )
    assert article.title == "Alerta sobre queimadas em área protegida"
    assert len(article.text) <= 120
    assert article.published_at == "2026-11-24"


def test_fetch_and_extract_url_validates_scheme_and_handles_http_errors():
    with pytest.raises(ValueError, match="http:// ou https://"):
        fetch_and_extract_url("ftp://exemplo.org/arquivo.txt")

    failing_session = MagicMock(spec=requests.Session)
    failing_resp = MagicMock(spec=requests.Response)
    failing_resp.url = "https://fora.test/404"
    failing_resp.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
    failing_session.get.return_value = failing_resp

    mock_inspector = MagicMock()
    mock_inspector.inspect_response.return_value = NetworkTelemetry(
        url="https://fora.test/404",
        final_url="https://fora.test/404",
        scheme="https",
        host="fora.test",
        port=443,
        status_code=404,
        error="HTTP 404 Not Found",
    )
    with pytest.raises(UrlExtractionError, match="Falha ao acessar URL"):
        fetch_and_extract_url(
            "https://fora.test/404",
            session=failing_session,
            inspector=mock_inspector,
        )

    empty_resp = MagicMock(spec=requests.Response)
    empty_resp.url = "https://vazia.test"
    empty_resp.text = "<html><head><title></title></head><body></body></html>"
    empty_session = MagicMock(spec=requests.Session)
    empty_session.get.return_value = empty_resp
    ok_inspector = MagicMock()
    ok_inspector.inspect_response.return_value = _dummy_telemetry("https://vazia.test")
    with pytest.raises(UrlExtractionError, match="Não foi possível extrair título ou texto"):
        fetch_and_extract_url(
            "https://vazia.test",
            session=empty_session,
            inspector=ok_inspector,
        )


def test_fetch_and_extract_url_returns_article_from_mocked_session_and_inspector():
    html = """
    <html><head>
      <meta property="og:title" content="Parque eólico entra em operação" />
    </head><body>
      <p>Geração renovável abastece 150 mil residências no semiárido brasileiro.</p>
    </body></html>
    """
    resp = MagicMock(spec=requests.Response)
    resp.url = "https://energia.test/eolica"
    resp.text = html
    session = MagicMock(spec=requests.Session)
    session.get.return_value = resp

    telemetry = _dummy_telemetry("https://energia.test/eolica")
    inspector = MagicMock()
    inspector.inspect_response.return_value = telemetry

    article = fetch_and_extract_url(
        "https://energia.test/eolica",
        session=session,
        inspector=inspector,
    )
    assert article.url == "https://energia.test/eolica"
    assert article.title == "Parque eólico entra em operação"
    assert "150 mil residências" in article.text
    assert article.telemetry.tls_version == "TLSv1.3"
    session.get.assert_called_once()
    inspector.inspect_response.assert_called_once()
