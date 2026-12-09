"""Only the dashboard, the CVAT UI and the origins in AUTOLABEL_CORS_ORIGINS may call the API from a browser."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config.settings import AppSettings, load_settings
from app.server import PlatformContainer, create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CVAT = "http://cvat.example:8080"
DEV_UI = "http://localhost:3000"
FOREIGN = "http://evil.example"
WRITE = "/api/review-log"


class CorsTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        settings = AppSettings(workspaces_dir=self.tmp, weights_dir=PROJECT_ROOT / "weights", cvat_host=CVAT,
                               cors_origins=[DEV_UI])
        self.ctx = PlatformContainer(settings=settings)
        self.addCleanup(lambda: self.ctx.guidelines._reader.shutdown(wait=True))
        self.api = TestClient(create_app(self.ctx))

    def _preflight(self, origin):
        return self.api.options(WRITE, headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                                "Access-Control-Request-Headers": "content-type"})

    def _post(self, origin, **kwargs):
        return self.api.post(WRITE, headers={"Origin": origin, **kwargs.pop("headers", {})}, **kwargs)

    def test_foreign_origin_gets_no_cors_for_a_write_endpoint(self):
        self.assertNotIn("access-control-allow-origin", self._preflight(FOREIGN).headers)
        res = self._post(FOREIGN, json={"entries": []})
        self.assertEqual(res.status_code, 403)
        self.assertNotIn("access-control-allow-origin", res.headers)

    def test_foreign_simple_request_is_refused_before_it_runs(self):
        # A text/plain POST needs no preflight: the browser sends it whatever CORS says.
        with patch("app.server.ReviewLogStore") as store:
            res = self._post(FOREIGN, content=b'{"entries": []}', headers={"Content-Type": "text/plain"})
        self.assertEqual(res.status_code, 403)
        store.assert_not_called()

    def test_cvat_and_configured_origins_may_write(self):
        for origin in (CVAT, DEV_UI):
            with self.subTest(origin=origin):
                self.assertEqual(self._preflight(origin).headers.get("access-control-allow-origin"), origin)
                res = self._post(origin, json={"entries": []})
                self.assertEqual(res.status_code, 200, res.text)
                self.assertEqual(res.headers.get("access-control-allow-origin"), origin)

    def test_dashboard_on_the_backend_itself_may_write(self):
        res = self._post("http://testserver", json={"entries": []})
        self.assertEqual(res.status_code, 200, res.text)

    def test_requests_without_origin_are_not_browser_pages(self):
        self.assertEqual(self.api.post(WRITE, json={"entries": []}).status_code, 200)

    def test_new_cvat_host_is_allowed_without_restart(self):
        self.ctx.refresh_settings(self.ctx.settings.model_copy(update={"cvat_host": "https://cvat.other"}))
        self.assertEqual(self._post("https://cvat.other", json={"entries": []}).status_code, 200)
        self.assertEqual(self._post(CVAT, json={"entries": []}).status_code, 403)

    def test_extra_origins_come_from_the_environment(self):
        env = {"AUTOLABEL_CORS_ORIGINS": " http://a.example:3000/ ,,http://b.example ", "CVAT_HOST": CVAT}
        with patch.dict(os.environ, env):
            settings = load_settings(env_path=self.tmp / "missing.env", root_dir=self.tmp)
        self.assertEqual(settings.allowed_origins(), [CVAT, "http://a.example:3000", "http://b.example"])


if __name__ == "__main__":
    unittest.main()
