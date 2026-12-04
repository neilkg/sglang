"""Scorer ownership for request admission, generated IDs, and PD retries."""

import hmac
import json
from uuid import uuid4

import msgspec

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_context,
    get_memory,
    get_observability,
    get_serving,
)

# Trusted routers use this reserved route when no scorer is ready.
UNSCORED_OWNER = "unscored"

_OWNER_TAG = "am1_"
_RESERVED_PREFIXES = (_OWNER_TAG, f"chatcmpl-{_OWNER_TAG}", f"cmpl-{_OWNER_TAG}")
_REBOOTSTRAP_PROOF_HEADER = "x-sglang-scorer-rebootstrap-proof"


class ScorerRoute(msgspec.Struct, kw_only=True):
    """Per-attempt scorer identity and the original tenant salt used for retries."""

    owner: str
    tenant_salt: str | None
    reprefill: bool = False
    resume_retraction: int | None = None

    @property
    def cache_salt(self) -> str:
        return f"sglang-scorer-v1:{self.owner}:{self.tenant_salt or ''}"

    def handoff_words(self, lora_id: str | None) -> list[int]:
        from sglang.srt.mem_cache.utils import storage_namespace_seed

        # Compare the scorer's adapter and tenant, independent of worker-local KV keys.
        digest = storage_namespace_seed(lora_id, self.cache_salt)
        return [int(digest[i : i + 8], 16) + 1 for i in range(0, 32, 8)]


def _score_owner():
    if get_context().is_config_namespace_published("serving"):
        return get_serving().activation_monitor_score_owner
    return None


def new_generation_id(owner=None):
    nonce = uuid4().hex
    owner = owner or _score_owner()
    if owner:
        return f"{_OWNER_TAG}{owner}_{nonce}"
    return nonce


def reject_reserved_caller_rids(obj, *, named=False, trusted_owner=None):
    """Reject caller rids that would prefix-match or impersonate owner-tagged rids."""
    if not named and not _score_owner():
        return
    for rid in obj.rid if isinstance(obj.rid, list) else [obj.rid]:
        # Aborts match rids by prefix, so a prefix of the tag would abort every
        # generated request on this replica.
        if isinstance(rid, str) and (
            rid.startswith(_RESERVED_PREFIXES)
            or _OWNER_TAG.startswith(rid)
            or (named and any(prefix.startswith(rid) for prefix in _RESERVED_PREFIXES))
        ):
            if trusted_owner is not None and any(
                rid.startswith(prefix + trusted_owner + "_")
                and len(rid) > len(prefix) + len(trusted_owner) + 1
                for prefix in _RESERVED_PREFIXES
            ):
                continue
            raise ValueError(
                f"rid {rid!r} is reserved for server-generated request IDs"
            )


def _rebootstrap_owner_proof(payload, key):
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hmac.digest(
        key.encode(), b"sglang-scorer-rebootstrap-v1\0" + body, "sha256"
    ).hex()


def scorer_rebootstrap_options(payload: dict) -> dict:
    if payload.get("scorer_owner") is None:
        return {}
    key = envs.SGLANG_SCORER_ROUTING_KEY.get()
    if not key:
        raise ValueError(
            "Named scorer PD rebootstrap requires a shared SGLANG_SCORER_ROUTING_KEY"
        )
    proof = _rebootstrap_owner_proof(payload, key)
    headers = {_REBOOTSTRAP_PROOF_HEADER: proof}
    if api_key := get_serving().api_key:
        headers["Authorization"] = _retry_authorization(proof, api_key)
    return {"headers": headers, "allow_redirects": False}


def _retry_authorization(proof, api_key):
    tag = hmac.digest(
        api_key.encode(), b"sglang-generate-retry-v1\0" + proof.encode(), "sha256"
    )
    return "SGLang-Retry " + tag.hex()


def _native_retry_route(scope):
    return (
        scope["type"] == "http"
        and scope["method"] == "POST"
        and scope["path"] == "/generate"
    )


def authorize_scorer_retry(scope, headers, api_key):
    # Admission verifies the payload bound to this credential before generation.
    proof = headers.get(_REBOOTSTRAP_PROOF_HEADER)
    if not (
        api_key
        and proof
        and len(proof) == 64
        and _native_retry_route(scope)
        and get_observability().activation_monitor_sidecar_owners
    ):
        return False
    return hmac.compare_digest(
        headers.get("authorization", "").encode(),
        _retry_authorization(proof, api_key).encode(),
    )


async def validate_scorer_owner(obj, request):
    """Resolve the admitted owner and retry status without mutating the request."""
    from sglang_activation_monitor_sidecar.routing import owner_id_from_address

    from sglang.srt.utils.auth import bearer_token_matches

    owners = get_observability().activation_monitor_sidecar_owners
    owner = obj.scorer_owner
    reprefill = False
    if owners and isinstance(owner, str) and ":" in owner:
        try:
            owner = owner_id_from_address(owner)
        except ValueError:
            raise ValueError("Unknown scorer_owner") from None
    if owner is not None and (
        not isinstance(owner, str)
        or not owners
        or (owner != UNSCORED_OWNER and owner not in owners)
    ):
        raise ValueError("Unknown scorer_owner")
    if request is not None:
        key = envs.SGLANG_SCORER_ROUTING_KEY.get()
        proof = request.headers.get(_REBOOTSTRAP_PROOF_HEADER)
        if proof is not None:
            if (
                not _native_retry_route(request.scope)
                or not owner
                or not key
                or any(header.startswith("x-override-") for header in request.headers)
                or not hmac.compare_digest(
                    proof.encode(),
                    _rebootstrap_owner_proof(await request.json(), key).encode(),
                )
            ):
                raise ValueError("Invalid trusted scorer rebootstrap proof")
            reprefill = True
        elif owner is not None and not bearer_token_matches(
            request.headers.get("x-sglang-scorer-authorization"), key
        ):
            raise ValueError(
                "Explicit scorer_owner requires trusted scorer routing credentials"
            )
    # Legacy sessions can adopt a saved slot without matching the radix key.
    if obj.session_params is not None or (
        obj.session_id is not None and get_memory().enable_session_radix_cache
    ):
        raise ValueError("Named scorer owners do not support session-owned KV slots")
    reject_reserved_caller_rids(obj, named=True, trusted_owner=owner)
    return (
        owner or get_observability().activation_monitor_sidecar_default_owner,
        reprefill,
    )


async def admit_scorer_owner(obj, request):
    obj.scorer_owner, obj.scorer_reprefill = await validate_scorer_owner(obj, request)
