"""Scorer ownership for request admission, generated IDs, and PD retries."""

import hmac
import json
from uuid import uuid4

from sglang.srt.runtime_context import (
    get_context,
    get_memory,
    get_observability,
    get_serving,
)

_OWNER_TAG = "am1_"
_RESERVED_PREFIXES = (_OWNER_TAG, f"chatcmpl-{_OWNER_TAG}", f"cmpl-{_OWNER_TAG}")
_REBOOTSTRAP_PROOF_HEADER = "x-sglang-scorer-rebootstrap-proof"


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
    key = get_serving().admin_api_key
    if not key:
        raise ValueError(
            "Named scorer PD rebootstrap requires a shared --admin-api-key"
        )
    # Authorize only this payload, without forwarding the key or following redirects.
    return {
        "headers": {_REBOOTSTRAP_PROOF_HEADER: _rebootstrap_owner_proof(payload, key)},
        "allow_redirects": False,
    }


async def admit_scorer_owner(obj, request):
    from sglang_activation_monitor_sidecar.routing import owner_id_from_address

    from sglang.srt.utils.auth import AuthLevel, decide_request_auth

    owners = get_observability().activation_monitor_sidecar_owners
    owner = obj.scorer_owner
    if owners and isinstance(owner, str) and ":" in owner:
        try:
            owner = owner_id_from_address(owner)
        except ValueError:
            raise ValueError("Unknown scorer_owner") from None
    if owner is not None and (
        not isinstance(owner, str) or not owners or owner not in owners
    ):
        raise ValueError("Unknown scorer_owner")
    if owner is not None and request is not None:
        key = get_serving().admin_api_key
        # Separate header permits keeping the normal /generate API key too.
        auth = request.headers.get(
            "x-sglang-scorer-authorization"
        ) or request.headers.get("authorization")
        proof = request.headers.get(_REBOOTSTRAP_PROOF_HEADER)
        if proof:
            body = await request.json()
            if (
                not key
                or any(header.startswith("x-override-") for header in request.headers)
                or not hmac.compare_digest(
                    proof.encode(), _rebootstrap_owner_proof(body, key).encode()
                )
            ):
                raise ValueError("Invalid trusted scorer rebootstrap proof")
            obj.scorer_reprefill = True
        elif not decide_request_auth(
            method="POST",
            path="/generate",
            authorization_header=auth,
            api_key=None,
            admin_api_key=key,
            auth_level=AuthLevel.ADMIN_FORCE,
        ).allowed:
            raise ValueError(
                "Explicit scorer_owner requires trusted worker credentials"
            )
    # Legacy sessions can adopt a saved slot without matching the radix key.
    if obj.session_params is not None or (
        obj.session_id is not None and get_memory().enable_session_radix_cache
    ):
        raise ValueError("Named scorer owners do not support session-owned KV slots")
    reject_reserved_caller_rids(obj, named=True, trusted_owner=owner)
    obj.scorer_owner = owner or min(owners)
