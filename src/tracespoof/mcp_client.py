"""Streamable HTTP JSON-RPC 2.0 client for VoiceStudio MCP."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Self
from urllib.parse import urljoin

import httpx


class VoiceStudioMCPError(RuntimeError):
    """Raised when VoiceStudio MCP returns a protocol or tool error."""


class VoiceStudioMCPClient:
    """Synchronous Streamable HTTP MCP client implementing SynthesisBackend."""

    PROTOCOL_VERSION = "2025-03-26"

    def __init__(
        self,
        mcp_url: str = "http://127.0.0.1:3802/mcp/",
        client_id: str = "claude-code",
        timeout_s: float = 600.0,
    ) -> None:
        self.mcp_url = mcp_url
        self.client_id = client_id
        self.timeout_s = timeout_s
        self._session_id: str | None = None
        self._request_id: int = 0
        self._initialized: bool = False
        self._http = httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-OmniVoice-Client-Id": self.client_id,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    @staticmethod
    def _parse_response(response: httpx.Response) -> dict[str, Any]:
        content_type = response.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            last_payload: dict[str, Any] | None = None
            for raw_line in response.text.splitlines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if not data_str:
                    continue
                try:
                    parsed = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                    last_payload = parsed
            if last_payload is None:
                raise VoiceStudioMCPError(
                    f"Empty or unparseable SSE response from {response.url}: {response.text[:300]}"
                )
            return last_payload

        if not response.text.strip():
            return {}
        return response.json()

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, notify: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params

        resp = self._http.post(self.mcp_url, headers=self._headers(), json=payload)
        resp.raise_for_status()

        session_hdr = resp.headers.get("mcp-session-id")
        if session_hdr:
            self._session_id = session_hdr

        if notify:
            return {}

        body = self._parse_response(resp)
        if "error" in body and body["error"] is not None:
            raise VoiceStudioMCPError(f"JSON-RPC error on {method}: {body['error']}")
        return body.get("result", {})

    def initialize(self) -> dict[str, Any]:
        """Perform MCP Streamable HTTP handshake."""
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "tracespoof", "version": "0.1.0"},
            },
        )
        self._rpc("notifications/initialized", notify=True)
        self._initialized = True
        return result

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke an MCP tool, initializing the session lazily if needed."""
        if not self._initialized:
            self.initialize()

        result = self._rpc(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )
        if result.get("isError"):
            raise VoiceStudioMCPError(f"MCP tool '{name}' returned error: {result}")

        if "structuredContent" in result and isinstance(result["structuredContent"], dict):
            sc = result["structuredContent"]
            if len(sc) == 1 and isinstance(sc.get("result"), str):
                try:
                    parsed = json.loads(sc["result"])
                    if isinstance(parsed, dict):
                        return parsed
                    return {"value": parsed}
                except json.JSONDecodeError:
                    return sc
            return sc

        content = result.get("content", [])
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text", "")
                    try:
                        parsed = json.loads(text)
                        if isinstance(parsed, dict):
                            return parsed
                        return {"value": parsed}
                    except json.JSONDecodeError:
                        return {"text": text}
        return result

    # --- SynthesisBackend contract ---

    def health_check(self) -> dict[str, Any]:
        return self.call_tool("check_health", {})

    def list_voices(self) -> dict[str, Any]:
        return self.call_tool("list_voices", {})

    def describe_voice(self, description: str) -> dict[str, Any]:
        return self.call_tool("describe_voice", {"description": description})

    def clone_voice(
        self,
        name: str,
        ref_wav: str,
        ref_text: str,
        lang: str,
        consent_basis: str = "speaker_permission",
        *,
        use_base64: bool = False,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "name": name,
            "ref_text": ref_text,
            "language": lang,
            "consent_basis": consent_basis,
        }
        if use_base64:
            raw = Path(ref_wav).read_bytes()
            args["ref_audio_base64"] = base64.b64encode(raw).decode("ascii")
        else:
            args["ref_audio_path"] = str(Path(ref_wav).resolve())
        return self.call_tool("clone_voice", args)

    def design_voice(self, name: str, description: str, lang: str) -> dict[str, Any]:
        return self.call_tool(
            "design_voice",
            {"name": name, "description": description, "language": lang},
        )

    def transcribe(
        self,
        wav_path: str,
        lang: str | None = None,
    ) -> dict[str, Any]:
        raw = Path(wav_path).read_bytes()
        args: dict[str, Any] = {
            "audio_base64": base64.b64encode(raw).decode("ascii"),
        }
        if lang:
            args["language"] = lang
        return self.call_tool("transcribe", args)

    def _extract_wav_bytes(self, res: dict[str, Any]) -> bytes:
        """Extract raw WAV bytes from VoiceStudio generate_speech result across output modes."""
        for key in ("audio_base64", "wav_base64", "data", "blob"):
            val = res.get(key)
            if isinstance(val, str) and len(val) > 64:
                return base64.b64decode(val)

        for key in ("file_path", "path", "audio_path"):
            val = res.get(key)
            if isinstance(val, str) and Path(val).exists():
                return Path(val).read_bytes()

        for key in ("audio_url", "url"):
            val = res.get(key)
            if isinstance(val, str) and val:
                full_url = urljoin(self.mcp_url, val)
                r = self._http.get(full_url)
                r.raise_for_status()
                return r.content

        # Check raw MCP content list for embedded binary resource
        for item in res.get("content", []):
            if isinstance(item, dict):
                if isinstance(item.get("data"), str):
                    return base64.b64decode(item["data"])
                resource = item.get("resource")
                if isinstance(resource, dict) and isinstance(resource.get("blob"), str):
                    return base64.b64decode(resource["blob"])

        raise VoiceStudioMCPError(
            f"generate_speech returned no decodable audio payload (keys={sorted(res.keys())})"
        )

    def synthesize(
        self,
        text: str,
        profile_id: str,
        lang: str,
        steps: int,
        out_wav: str,
        *,
        speed: float = 1.0,
        trim_engine_silence: bool = True,
    ) -> dict[str, Any]:
        res = self.call_tool(
            "generate_speech",
            {
                "text": text,
                "profile_id": profile_id,
                "language": lang,
                "steps": steps,
                "speed": speed,
                "format": "wav",
                "trim_engine_silence": trim_engine_silence,
            },
        )
        wav_bytes = self._extract_wav_bytes(res)
        if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
            raise VoiceStudioMCPError(
                f"Invalid RIFF/WAVE payload received ({len(wav_bytes)} bytes)"
            )
        target = Path(out_wav)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        part.write_bytes(wav_bytes)
        part.replace(target)
        return res
