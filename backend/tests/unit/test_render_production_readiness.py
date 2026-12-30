"""Unit tests for Phase 2 Render production backend & database readiness."""

from __future__ import annotations

import os
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from app.core.config import Settings, normalize_database_url
from app.core.exceptions import PayloadTooLargeError, StorageOperationError
from app.core.rate_limit import (
    InMemorySlidingWindowRateLimiter,
    extract_client_ip,
)
from app.main import create_app
from app.services.document_storage_service import DocumentStorageService
from app.services.embedding.sentence_transformer_provider import (
    SentenceTransformerEmbeddingProvider,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. PostgreSQL URL Normalization Tests
# ---------------------------------------------------------------------------


class TestDatabaseUrlNormalization:
    """Verify safe SQLAlchemy 2.x PostgreSQL URL normalization."""

    def test_normalizes_postgres_scheme(self) -> None:
        raw = "postgres://docqa_user:s3cr3t@dpg-abc123-a:5432/docqa_prod"
        normalized = normalize_database_url(raw)
        assert normalized == "postgresql+psycopg2://docqa_user:s3cr3t@dpg-abc123-a:5432/docqa_prod"
        parsed = make_url(normalized)
        assert parsed.drivername == "postgresql+psycopg2"
        assert parsed.username == "docqa_user"
        assert parsed.password == "s3cr3t"
        assert parsed.host == "dpg-abc123-a"
        assert parsed.port == 5432
        assert parsed.database == "docqa_prod"

    def test_normalizes_postgresql_scheme(self) -> None:
        raw = "postgresql://docqa_user:pass123@db.internal:5432/docqa"
        normalized = normalize_database_url(raw)
        assert normalized == "postgresql+psycopg2://docqa_user:pass123@db.internal:5432/docqa"
        assert make_url(normalized).drivername == "postgresql+psycopg2"

    def test_preserves_already_normalized_psycopg2_url(self) -> None:
        raw = "postgresql+psycopg2://docqa:devpass@localhost:5432/docqa"
        normalized = normalize_database_url(raw)
        assert normalized == raw
        assert make_url(normalized).drivername == "postgresql+psycopg2"

    def test_preserves_query_parameters_and_encoded_credentials(self) -> None:
        raw = (
            "postgres://user_name:p%40ss%3Aword@dpg-xyz-a.oregon-postgres.render.com:5432/"
            "docqa_db?sslmode=require&connect_timeout=10"
        )
        normalized = normalize_database_url(raw)
        assert normalized.startswith("postgresql+psycopg2://user_name:p%40ss%3Aword@")
        assert normalized.endswith("?sslmode=require&connect_timeout=10")
        parsed = make_url(normalized)
        assert parsed.query["sslmode"] == "require"
        assert parsed.query["connect_timeout"] == "10"

    def test_does_not_mutate_original_environment_variable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = "postgres://docqa:secretpass@db.example:5432/docqa"
        monkeypatch.setenv("DATABASE_URL", original)
        settings = Settings(_env_file=None)
        assert settings.sqlalchemy_database_url == (
            "postgresql+psycopg2://docqa:secretpass@db.example:5432/docqa"
        )
        assert os.environ["DATABASE_URL"] == original

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "mysql://user:supersecret@localhost:3306/db",
            "sqlite:///./local.db",
            "not-a-valid-url-with-supersecret",
            "postgres://user:supersecret@:5432/",
        ],
    )
    def test_rejects_invalid_or_unsupported_urls_without_leaking_credentials(
        self, bad_url: str
    ) -> None:
        with pytest.raises(ValueError) as exc_info:
            normalize_database_url(bad_url)
        assert "supersecret" not in str(exc_info.value)

    def test_settings_rejects_invalid_database_url_early(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None, database_url="mysql://u:topsecret@host:3306/db")
        assert "topsecret" not in str(exc_info.value)

    def test_missing_database_url_falls_back_to_postgres_components(self) -> None:
        settings = Settings(
            _env_file=None,
            database_url=None,
            postgres_host="db",
            postgres_port=5432,
            postgres_db="docqa",
            postgres_user="docqa",
            postgres_password="dev",
        )
        assert settings.sqlalchemy_database_url == "postgresql+psycopg2://docqa:dev@db:5432/docqa"


# ---------------------------------------------------------------------------
# 2. Persistent Storage Initialization Tests
# ---------------------------------------------------------------------------


class TestPersistentStorageInitialization:
    """Verify configurable storage directory initialization, permissions, and persistence."""

    def test_ensure_writable_creates_nested_subdirectories(self, tmp_path: Path) -> None:
        mount_dir = tmp_path / "var" / "data" / "storage"
        settings = Settings(_env_file=None, storage_dir=str(mount_dir))
        service = DocumentStorageService(settings)

        resolved = service.ensure_writable()
        assert resolved == mount_dir.resolve()
        assert (mount_dir / "originals").is_dir()
        assert (mount_dir / ".tmp").is_dir()
        assert (mount_dir / ".trash").is_dir()

    def test_ensure_writable_raises_clear_error_on_permission_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = Settings(_env_file=None, storage_dir=str(tmp_path / "storage"))
        service = DocumentStorageService(settings)

        def _deny_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
            raise PermissionError("Permission denied")

        monkeypatch.setattr("app.services.document_storage_service.tempfile.mkstemp", _deny_mkstemp)

        with pytest.raises(StorageOperationError) as exc_info:
            service.ensure_writable()
        assert "not writable" in exc_info.value.message.lower()

    def test_stored_document_persists_across_service_reinstantiation(self, tmp_path: Path) -> None:
        mount_dir = tmp_path / "persistent_disk" / "storage"
        settings = Settings(_env_file=None, storage_dir=str(mount_dir))

        service_before_restart = DocumentStorageService(settings)
        doc_id = uuid.uuid4()
        stored = service_before_restart.save_uploaded_stream(
            document_id=doc_id,
            file_stream=BytesIO(b"Persistent content across restarts."),
            raw_filename="sample.txt",
            declared_mime_type="text/plain",
        )

        # Simulate container restart with a brand-new service instance on the same mount.
        service_after_restart = DocumentStorageService(settings)
        resolved = service_after_restart.resolve_safe_path(stored.relative_storage_path)
        assert resolved.exists()
        assert resolved.read_bytes() == b"Persistent content across restarts."

        # Existing two-phase deletion continues to work cleanly.
        staged = service_after_restart.stage_delete(
            document_id=doc_id,
            relative_storage_path=stored.relative_storage_path,
        )
        assert not resolved.exists()
        service_after_restart.commit_staged_delete(staged)
        assert staged.staged_dir is None or not staged.staged_dir.exists()


# ---------------------------------------------------------------------------
# 3. Embedding Model Cache & Preload Tests
# ---------------------------------------------------------------------------


class _FakeMiniLM:
    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts: list[str], **_kwargs: Any) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]


class TestEmbeddingModelConfiguration:
    """Verify HF_HOME config, singleton reuse, 384-dim output, and preload diagnostics."""

    def setup_method(self) -> None:
        SentenceTransformerEmbeddingProvider.clear_cache()

    def teardown_method(self) -> None:
        SentenceTransformerEmbeddingProvider.clear_cache()

    def test_hf_home_setting_resolves_path(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "hf_cache"
        settings = Settings(_env_file=None, hf_home=str(cache_dir))
        assert settings.resolved_hf_home_path == cache_dir.resolve()

    def test_preload_reuses_single_model_instance_and_preserves_384_dims(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        load_calls: list[tuple[str, str]] = []

        def fake_loader(model_name: str, device: str) -> _FakeMiniLM:
            load_calls.append((model_name, device))
            return _FakeMiniLM()

        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        provider_a = SentenceTransformerEmbeddingProvider(model_loader=fake_loader)
        provider_b = SentenceTransformerEmbeddingProvider(model_loader=fake_loader)

        diag = provider_a.preload()
        vectors = provider_b.embed_texts(["zero trust architecture"])

        assert len(load_calls) == 1
        assert diag["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert diag["expected_dimension"] == 384
        assert diag["device"] == "cpu"
        assert len(vectors) == 1
        assert len(vectors[0]) == 384

    def test_lifespan_preloads_model_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_provider = MagicMock()
        fake_provider.preload.return_value = {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "expected_dimension": 384,
            "device": "cpu",
            "hf_home": str(tmp_path / "hf"),
        }
        monkeypatch.setattr("app.main.get_embedding_provider", lambda _s: fake_provider)

        settings = Settings(
            _env_file=None,
            storage_dir=str(tmp_path / "storage"),
            hf_home=str(tmp_path / "hf"),
            preload_embedding_model=True,
        )
        app = create_app(settings)
        with TestClient(app) as client:
            resp = client.get("/health/live")
            assert resp.status_code == 200
        fake_provider.preload.assert_called_once()


# ---------------------------------------------------------------------------
# 4. API Rate Limiting Tests
# ---------------------------------------------------------------------------


class TestRateLimiting:
    """Verify configurable per-IP rate limiting, HTTP 429 envelopes, and proxy safety."""

    def test_sliding_window_limiter_allows_blocks_and_recovers(self) -> None:
        limiter = InMemorySlidingWindowRateLimiter()
        d1 = limiter.check(
            bucket="answers", client_ip="10.0.0.1", limit=2, window_seconds=60, now=100.0
        )
        d2 = limiter.check(
            bucket="answers", client_ip="10.0.0.1", limit=2, window_seconds=60, now=105.0
        )
        d3 = limiter.check(
            bucket="answers", client_ip="10.0.0.1", limit=2, window_seconds=60, now=110.0
        )
        other_ip = limiter.check(
            bucket="answers", client_ip="10.0.0.2", limit=2, window_seconds=60, now=110.0
        )
        after_window = limiter.check(
            bucket="answers", client_ip="10.0.0.1", limit=2, window_seconds=60, now=161.0
        )

        assert d1.allowed and d1.remaining == 1
        assert d2.allowed and d2.remaining == 0
        assert not d3.allowed and d3.retry_after_seconds == 50
        assert other_ip.allowed
        assert after_window.allowed

    def test_extract_client_ip_prevents_xff_spoofing(self) -> None:
        mock_req = MagicMock()
        mock_req.client.host = "198.51.100.5"
        mock_req.headers = {"x-forwarded-for": "1.2.3.4, 5.6.7.8, 203.0.113.99"}

        # Untrusted proxy: X-Forwarded-For is completely ignored.
        assert (
            extract_client_ip(mock_req, trust_proxy_headers=False, trusted_proxy_hops=1)
            == "198.51.100.5"
        )
        # Trusted single edge proxy: rightmost IP is the true client, not attacker's 1.2.3.4.
        assert (
            extract_client_ip(mock_req, trust_proxy_headers=True, trusted_proxy_hops=1)
            == "203.0.113.99"
        )
        # Two trusted hops: second from right.
        assert (
            extract_client_ip(mock_req, trust_proxy_headers=True, trusted_proxy_hops=2)
            == "5.6.7.8"
        )

    def test_middleware_enforces_429_and_retry_after_on_protected_routes(
        self, tmp_path: Path
    ) -> None:
        settings = Settings(
            _env_file=None,
            storage_dir=str(tmp_path / "storage"),
            rate_limit_enabled=True,
            rate_limit_window_seconds=60,
            rate_limit_answers_per_minute=1,
            rate_limit_messages_per_minute=1,
            rate_limit_uploads_per_minute=1,
            rate_limit_reindex_per_minute=1,
            trust_proxy_headers=False,
        )
        app = create_app(settings)
        with TestClient(app) as client:
            # First request passes the rate limiter, consuming the single allowed token.
            r1 = client.post("/api/v1/answers", json={})
            assert r1.status_code != 429
            assert r1.headers.get("X-RateLimit-Limit") == "1"
            assert r1.headers.get("X-RateLimit-Remaining") == "0"

            # Second request — even with forged X-Forwarded-For — is blocked with 429.
            r2 = client.post(
                "/api/v1/answers",
                json={},
                headers={"X-Forwarded-For": "203.0.113.77"},
            )
            assert r2.status_code == 429
            assert int(r2.headers["Retry-After"]) >= 1
            body = r2.json()
            assert body["error_code"] == "rate_limit_exceeded"
            assert "retry_after_seconds" in body["details"]

            # Health endpoints are not rate-limited.
            assert client.get("/health/live").status_code == 200

            # Conversation messages endpoint has its own independent bucket.
            conv_id = uuid.uuid4()
            m1 = client.post(f"/api/v1/conversations/{conv_id}/messages", json={})
            assert m1.status_code != 429
            m2 = client.post(f"/api/v1/conversations/{conv_id}/messages", json={})
            assert m2.status_code == 429

            # Document upload endpoint has its own independent bucket.
            u1 = client.post("/api/v1/documents/upload")
            assert u1.status_code != 429
            u2 = client.post("/api/v1/documents/upload")
            assert u2.status_code == 429

            # Document reindex endpoint has its own independent bucket.
            doc_id = uuid.uuid4()
            x1 = client.post(f"/api/v1/documents/{doc_id}/reindex")
            assert x1.status_code != 429
            x2 = client.post(f"/api/v1/documents/{doc_id}/reindex")
            assert x2.status_code == 429

    def test_rate_limiting_disabled_by_default(self, tmp_path: Path) -> None:
        settings = Settings(_env_file=None, storage_dir=str(tmp_path / "storage"))
        assert settings.effective_rate_limit_enabled is False
        app = create_app(settings)
        with TestClient(app) as client:
            for _ in range(5):
                resp = client.post("/api/v1/answers", json={})
                assert resp.status_code != 429


# ---------------------------------------------------------------------------
# 5. Public Demo Mode Safeguard Tests
# ---------------------------------------------------------------------------


class TestPublicDemoModeSafeguards:
    """Verify public demo mode protects shared documents and conversations."""

    def test_demo_mode_applies_stricter_effective_limits(self) -> None:
        settings = Settings(
            _env_file=None,
            public_demo_mode=True,
            max_upload_size_mb=25,
            demo_max_upload_size_mb=8,
            max_extraction_pages=1000,
            demo_max_extraction_pages=120,
            rate_limit_enabled=False,
            rate_limit_answers_per_minute=20,
            demo_rate_limit_answers_per_minute=6,
        )
        assert settings.effective_max_upload_size_mb == 8
        assert settings.max_upload_size_bytes == 8 * 1024 * 1024
        assert settings.effective_max_extraction_pages == 120
        assert settings.effective_rate_limit_enabled is True
        assert settings.effective_rate_limit_answers_per_minute == 6

    def test_demo_mode_blocks_destructive_and_reindex_routes(self, tmp_path: Path) -> None:
        settings = Settings(
            _env_file=None,
            storage_dir=str(tmp_path / "storage"),
            public_demo_mode=True,
            demo_allow_uploads=False,
        )
        app = create_app(settings)
        doc_id = uuid.uuid4()
        conv_id = uuid.uuid4()

        with TestClient(app) as client:
            for method, path in [
                ("DELETE", f"/api/v1/documents/{doc_id}"),
                ("POST", f"/api/v1/documents/{doc_id}/reindex"),
                ("DELETE", f"/api/v1/conversations/{conv_id}"),
                ("DELETE", f"/api/v1/conversations/{conv_id}/documents/{doc_id}"),
                ("POST", "/api/v1/documents/upload"),
            ]:
                resp = client.request(method, path)
                assert resp.status_code == 403, (
                    f"Expected 403 for {method} {path}, got {resp.status_code}"
                )
                body = resp.json()
                assert body["error_code"] == "demo_mode_restricted"
                assert "public demo mode" in body["message"].lower()

            # Read/health and Q&A endpoints are NOT blocked with 403 demo restriction.
            assert client.get("/health/live").status_code == 200
            assert client.get("/").status_code == 200
            assert client.post("/api/v1/answers", json={}).status_code != 403
            msg_resp = client.post(f"/api/v1/conversations/{conv_id}/messages", json={})
            assert msg_resp.status_code != 403

    def test_demo_upload_boundary_rejects_oversized_and_cleans_tmp(self, tmp_path: Path) -> None:
        settings = Settings(
            _env_file=None,
            storage_dir=str(tmp_path / "storage"),
            public_demo_mode=True,
            demo_allow_uploads=True,
            max_upload_size_mb=25,
            demo_max_upload_size_mb=1,
        )
        service = DocumentStorageService(settings)
        oversized_stream = BytesIO(b"a" * (1 * 1024 * 1024 + 128))
        with pytest.raises(PayloadTooLargeError) as exc_info:
            service.save_uploaded_stream(
                document_id=uuid.uuid4(),
                file_stream=oversized_stream,
                raw_filename="too_big.txt",
                declared_mime_type="text/plain",
            )
        assert exc_info.value.status_code == 413
        assert "1 MB" in exc_info.value.message
        assert list((tmp_path / "storage" / ".tmp").glob("*.part")) == []

        app = create_app(settings)
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/documents/upload",
                headers={"Content-Length": str(5 * 1024 * 1024)},
                content=b"",
            )
            assert resp.status_code == 413
            body = resp.json()
            assert body["error_code"] == "payload_too_large"
            assert "1 MB" in body["message"]

    def test_extraction_factory_enforces_demo_and_local_page_limits(self) -> None:
        from app.services.extraction.extraction_factory import ExtractionFactory

        local_settings = Settings(
            _env_file=None,
            public_demo_mode=False,
            max_extraction_pages=1000,
            demo_max_extraction_pages=150,
        )
        demo_settings = Settings(
            _env_file=None,
            public_demo_mode=True,
            max_extraction_pages=1000,
            demo_max_extraction_pages=150,
        )
        local_pdf = ExtractionFactory(local_settings).get_extractor(".pdf")
        demo_pdf = ExtractionFactory(demo_settings).get_extractor(".pdf")
        assert local_pdf.max_pages == 1000  # type: ignore[attr-defined]
        assert demo_pdf.max_pages == 150  # type: ignore[attr-defined]

    def test_proxy_headers_missing_malformed_and_per_ip_isolation(self, tmp_path: Path) -> None:
        missing_req = MagicMock()
        missing_req.client.host = "198.51.100.9"
        missing_req.headers = {}
        assert (
            extract_client_ip(missing_req, trust_proxy_headers=True, trusted_proxy_hops=1)
            == "198.51.100.9"
        )

        malformed_req = MagicMock()
        malformed_req.client.host = "198.51.100.9"
        malformed_req.headers = {"x-forwarded-for": " , not-an-ip, ???, 999.999.999.999 "}
        assert (
            extract_client_ip(malformed_req, trust_proxy_headers=True, trusted_proxy_hops=1)
            == "198.51.100.9"
        )

        settings = Settings(
            _env_file=None,
            storage_dir=str(tmp_path / "storage"),
            rate_limit_enabled=True,
            rate_limit_answers_per_minute=1,
            trust_proxy_headers=True,
            trusted_proxy_hops=1,
        )
        app = create_app(settings)
        with TestClient(app) as client:
            a1 = client.post(
                "/api/v1/answers",
                json={},
                headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.10"},
            )
            assert a1.status_code != 429
            a2 = client.post(
                "/api/v1/answers",
                json={},
                headers={"X-Forwarded-For": "9.9.9.9, 203.0.113.10"},
            )
            assert a2.status_code == 429
            b1 = client.post(
                "/api/v1/answers",
                json={},
                headers={"X-Forwarded-For": "203.0.113.20"},
            )
            assert b1.status_code != 429


# ---------------------------------------------------------------------------
# 6. Docker, Entrypoint & Render Blueprint Configuration Tests
# ---------------------------------------------------------------------------


class TestDeploymentArtifactsConfiguration:
    """Verify dynamic PORT binding, non-root UID, and secret-free Render Blueprint."""

    def test_entrypoint_uses_dynamic_port_single_worker_and_proxy_headers(self) -> None:
        entrypoint = (REPO_ROOT / "backend" / "entrypoint.sh").read_text(encoding="utf-8")
        assert 'BIND_PORT="${PORT:-8000}"' in entrypoint
        assert 'WORKERS="${UVICORN_WORKERS:-1}"' in entrypoint
        assert 'PROXY_ALLOW_IPS="${FORWARDED_ALLOW_IPS:-127.0.0.1}"' in entrypoint
        assert "exec uvicorn app.main:app" in entrypoint
        assert "--host 0.0.0.0" in entrypoint
        assert '--port "${BIND_PORT}"' in entrypoint
        assert "--proxy-headers" in entrypoint
        assert "--forwarded-allow-ips=" in entrypoint

    def test_dockerfile_avoids_hardcoded_port_cmd_and_pins_non_root_uid(self) -> None:
        dockerfile = (REPO_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
        assert "groupadd --gid 1000 appuser" in dockerfile
        assert "useradd --uid 1000 --gid 1000" in dockerfile
        assert "USER appuser" in dockerfile
        assert "PRECACHE_EMBEDDING_MODEL" in dockerfile
        assert 'CMD ["uvicorn"' not in dockerfile

    def test_render_blueprint_defines_required_services_without_secrets(self) -> None:
        blueprint = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
        assert "docqa-postgres" in blueprint
        assert "docqa-backend" in blueprint
        assert blueprint.count("region: oregon") == 2
        assert "plan: basic-256mb" in blueprint
        assert "plan: standard" in blueprint
        assert "FORWARDED_ALLOW_IPS" in blueprint
        assert "10.0.0.0/8" in blueprint
        assert "healthCheckPath: /health/ready" in blueprint
        assert "preDeployCommand: alembic upgrade head" in blueprint
        assert "mountPath: /var/data" in blueprint
        assert "STORAGE_DIR" in blueprint
        assert "/var/data/storage" in blueprint
        assert "HF_HOME" in blueprint
        assert "/var/data/hf_cache" in blueprint
        assert "UVICORN_WORKERS" in blueprint
        assert "GEMINI_API_KEY" in blueprint
        assert "sync: false" in blueprint
        # Ensure no accidental hardcoded Google API key pattern exists in render.yaml.
        assert "AIza" not in blueprint
