"""Testes estruturais offline dos arquivos Docker, Compose e documentação."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dockerfiles_and_nginx_configuration_are_consistent():
    backend_dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    frontend_dockerfile = (PROJECT_ROOT / "frontend" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    nginx_conf = (PROJECT_ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")

    assert "uvicorn" in backend_dockerfile
    assert "src.api.main:app" in backend_dockerfile
    assert "CHATBOT_DB_PATH=/app/data/monitor_ambiental.db" in backend_dockerfile
    assert "HF_HOME=/app/.cache/huggingface" in backend_dockerfile
    assert "/api/health" in backend_dockerfile

    assert "npm run build" in frontend_dockerfile
    assert "nginx:1.27-alpine" in frontend_dockerfile
    assert "location /api/" in nginx_conf
    assert "proxy_pass http://backend:8000;" in nginx_conf
    assert "try_files $uri $uri/ /index.html;" in nginx_conf


def test_docker_compose_defines_services_and_persistent_volumes():
    compose_text = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    for expected in (
        "backend:",
        "frontend:",
        "8000:8000",
        "3000:80",
        "sqlite_data:/app/data",
        "hf_cache:/app/.cache/huggingface",
        "volumes:",
    ):
        assert expected in compose_text

    assert (PROJECT_ROOT / ".dockerignore").exists()
    assert (PROJECT_ROOT / "frontend" / ".dockerignore").exists()
    assert (PROJECT_ROOT / ".env.example").exists()
