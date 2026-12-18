"""Read-only deployment checks plus one deterministic engineering request."""

import argparse
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx


class Assets(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.paths: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        props = dict(attrs)
        path = props.get("src") if tag == "script" else props.get("href")
        if path and path.startswith("/assets/") and path.endswith((".js", ".css")):
            self.paths.append(path)


def check(front: str, back: str) -> None:
    for url in (front, back):
        u = urlsplit(url)
        if u.scheme != "https" and not (
            u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1")
        ):
            raise ValueError("Supply HTTPS origins or loopback HTTP.")
        if not u.hostname or u.username or u.path or u.query or u.fragment:
            raise ValueError("Supply bare origins without credentials or paths.")
    with httpx.Client(timeout=90, headers={"Origin": front}) as c:

        def verify(r: httpx.Response, status: int = 200) -> None:
            if r.status_code != status:
                raise RuntimeError(
                    f"{r.request.url.path} returned {r.status_code}, expected {status}"
                )

        health = c.get(back + "/health")
        verify(health)
        if health.json() != {"status": "ok"}:
            raise RuntimeError("Health contract mismatch")
        home = c.get(front)
        verify(home)
        assets = Assets()
        assets.feed(home.text)
        if not any(p.endswith(".js") for p in assets.paths):
            raise RuntimeError("Missing JS")
        js = ""
        for path in assets.paths:
            asset = c.get(urljoin(front, path))
            verify(asset)
            if "text/html" in asset.headers.get("content-type", ""):
                raise RuntimeError("Asset served HTML")
            if path.endswith(".js"):
                js += asset.text
        if back not in js and front != back:
            raise RuntimeError("Verify VITE_API_BASE_URL in bundle")
        url = back + "/api/v1/engineer"
        pre = c.options(
            url,
            headers={
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        verify(pre)
        if pre.headers.get("access-control-allow-origin") != front:
            raise RuntimeError("CORS preflight failed")
        verify(c.post(url, json={"prompt": "", "use_llm_analysis": False}), 422)
        instant = c.post(
            url,
            json={"prompt": "Translate hello into French.", "use_llm_analysis": False},
        )
        verify(instant)
        data = instant.json()
        if (
            instant.headers.get("access-control-allow-origin") != front
            or not data["engineered_prompt"]
            or data["engineering_usage"]["total_calls"] != 0
        ):
            raise RuntimeError("Instant response or CORS mismatch")
        print(
            "PASS health, assets, origin, preflight, invalid input, Instant (zero provider calls)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frontend")
    parser.add_argument("backend")
    args = parser.parse_args()
    check(args.frontend.rstrip("/"), args.backend.rstrip("/"))
