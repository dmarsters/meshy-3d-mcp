"""
Meshy 3D MCP Server — Orbit Composer Integration
==================================================

FastMCP server that bridges morphospace navigation to Meshy's Text-to-3D API.

Architecture:
  Orbit Composer frontend
    → existing domain MCP servers (catastrophe, surface, diatom, etc.)
    → THIS server (meshy_3d_mcp)
      → prompt distillation layer (multi-domain → ≤600 char prompts)
      → Meshy API client (preview → poll → refine → poll)
      → returns model URLs (GLB/FBX/USDZ)

Tools:
  Layer 1 (taxonomy):
    meshy_get_server_info        — server metadata & capabilities
    meshy_list_domain_affinities — show geometry/texture channel routing

  Layer 2 (deterministic):
    meshy_distill_prompts        — compress multi-domain vocab → Meshy prompts
    meshy_derive_parameters      — morphospace state → Meshy API params

  Layer 3 (API lifecycle):
    meshy_generate_3d            — full pipeline: distill + preview + refine
    meshy_create_preview         — start preview task only
    meshy_create_refine          — start refine from completed preview
    meshy_check_task             — poll task status
    meshy_list_tasks             — list recent tasks

Environment:
    MESHY_API_KEY               — required, your Meshy API key

Deployment:
    # Local (stdio)
    python meshy_3d_mcp_server.py

    # Remote (streamable HTTP for Orbit Composer)
    python meshy_3d_mcp_server.py --transport http --port 8400
"""

import os
import json
import asyncio
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict
from fastmcp import FastMCP

import httpx

# ---------------------------------------------------------------------------
# Prompt Distillation (inlined from prompt_distillation.py)
# ---------------------------------------------------------------------------
# We inline the core distillation logic so this server is self-contained.
# For development, the full prompt_distillation.py module has additional
# helpers and the detailed self-test.

import math

DOMAIN_CHANNEL_AFFINITY: Dict[str, tuple] = {
    "catastrophe":          (0.85, 0.15),
    "diatom":               (0.80, 0.20),
    "slime_mold":           (0.90, 0.10),
    "mobile_sculpture":     (0.85, 0.15),
    "square_dance":         (0.75, 0.25),
    "deformation":          (0.80, 0.20),
    "surface_design":       (0.10, 0.90),
    "eye_makeup":           (0.15, 0.85),
    "terpene":              (0.10, 0.90),
    "reflective_surfaces":  (0.05, 0.95),
    "wig":                  (0.20, 0.80),
    "brassiere":            (0.30, 0.70),
    "microscopy":           (0.45, 0.55),
    "nuclear":              (0.50, 0.50),
    "heraldic":             (0.40, 0.60),
    "spark_dynamics":       (0.40, 0.60),
    "window_display":       (0.35, 0.65),
}

STRUCTURAL_CATEGORIES = {
    "structure", "form", "geometry", "topology", "depth", "shape", "silhouette"
}
SURFACE_CATEGORIES = {
    "material", "finish", "lighting", "light_interaction", "color_palette",
    "micro_texture", "organic_surface", "synthetic_surface", "pattern_scale",
    "optical_properties", "color_associations"
}


def _compute_parameter_emphasis(domain_state: Dict[str, float]) -> tuple:
    geo_signals, tex_signals = [], []
    for param, value in domain_state.items():
        p = param.lower()
        if any(k in p for k in ["sharpness", "complexity", "detail", "structural",
                                 "form", "geometric", "topology", "branching",
                                 "symmetry", "dimensional", "depth"]):
            geo_signals.append(value)
        if any(k in p for k in ["optical", "intensity", "saturation", "color",
                                 "illumination", "luminous", "specular", "finish",
                                 "iridescen", "glossy", "reflecti", "texture"]):
            tex_signals.append(value)
    geo_mean = sum(geo_signals) / len(geo_signals) if geo_signals else 0.5
    tex_mean = sum(tex_signals) / len(tex_signals) if tex_signals else 0.5
    return (0.5 + geo_mean, 0.5 + tex_mean)


def _deduplicate_tokens(tokens):
    seen = {}
    for t in tokens:
        key = t["text"].lower().strip()
        if key not in seen or t["weight"] > seen[key]["weight"]:
            seen[key] = t
    sorted_keys = sorted(seen.keys(), key=len, reverse=True)
    surviving = {}
    for key in sorted_keys:
        if not any(key != ek and key in ek for ek in surviving):
            surviving[key] = seen[key]
    return list(surviving.values())


def _pack_tokens(tokens, budget):
    if budget <= 0:
        return ("", 0, len(tokens))
    selected, used_chars = [], 0
    domain_counts = {}
    unique_domains = len(set(t["domain_id"] for t in tokens))
    max_per = max(3, 15 // max(1, unique_domains))
    for t in tokens:
        dc = domain_counts.get(t["domain_id"], 0)
        if dc >= max_per:
            continue
        needed = len(t["text"]) + (2 if selected else 0)
        if used_chars + needed > budget:
            continue
        selected.append(t)
        used_chars += needed
        domain_counts[t["domain_id"]] = dc + 1
    prompt = ", ".join(t["text"] for t in selected)
    return (prompt, len(selected), len(tokens) - len(selected))


def distill_prompts_core(
    domain_states: Dict[str, Dict[str, float]],
    domain_vocabularies: Dict[str, Dict[str, List[str]]],
    pedal_chain_order: Optional[List[str]] = None,
    char_budget: int = 600,
    style_prefix: str = "",
    subject_hint: str = "",
) -> dict:
    """Core distillation — returns dict (not dataclass) for JSON serialization."""
    if pedal_chain_order is None:
        pedal_chain_order = sorted(domain_states.keys())

    n = len(pedal_chain_order)
    pos_w = {d: (1.0 - 0.6 * i / max(1, n - 1)) for i, d in enumerate(pedal_chain_order)}

    geo_tokens, tex_tokens = [], []
    channel_weights = {}

    for domain_id in pedal_chain_order:
        state = domain_states.get(domain_id, {})
        vocab = domain_vocabularies.get(domain_id, {})
        if not vocab:
            continue
        base_geo, base_tex = DOMAIN_CHANNEL_AFFINITY.get(domain_id, (0.5, 0.5))
        geo_boost, tex_boost = _compute_parameter_emphasis(state)
        pw = pos_w.get(domain_id, 0.5)
        gw = pw * base_geo * geo_boost
        tw = pw * base_tex * tex_boost
        channel_weights[domain_id] = {"geometry": round(gw, 3), "texture": round(tw, 3)}

        for category, keywords in vocab.items():
            cl = category.lower()
            if cl in STRUCTURAL_CATEGORIES:
                cgb, ctb = 0.9, 0.1
            elif cl in SURFACE_CATEGORIES:
                cgb, ctb = 0.1, 0.9
            else:
                cgb, ctb = base_geo, base_tex

            for kw in keywords:
                kw_clean = kw.strip()
                if not kw_clean:
                    continue
                gwt = gw * cgb
                twt = tw * ctb
                if gwt > 0.05:
                    geo_tokens.append({"text": kw_clean, "domain_id": domain_id,
                                       "category": category, "weight": gwt})
                if twt > 0.05:
                    tex_tokens.append({"text": kw_clean, "domain_id": domain_id,
                                       "category": category, "weight": twt})

    geo_tokens = _deduplicate_tokens(geo_tokens)
    tex_tokens = _deduplicate_tokens(tex_tokens)
    geo_tokens.sort(key=lambda t: t["weight"], reverse=True)
    tex_tokens.sort(key=lambda t: t["weight"], reverse=True)

    pfx_budget = (len(style_prefix) + 2) if style_prefix else 0
    geo_reserved = pfx_budget + ((len(subject_hint) + 2) if subject_hint else 0)

    geo_prompt, geo_used, geo_dropped = _pack_tokens(geo_tokens, char_budget - geo_reserved)
    tex_prompt, tex_used, tex_dropped = _pack_tokens(tex_tokens, char_budget - pfx_budget)

    if subject_hint and geo_prompt:
        geo_prompt = f"{subject_hint}, {geo_prompt}"
    elif subject_hint:
        geo_prompt = subject_hint
    if style_prefix:
        geo_prompt = f"{style_prefix}, {geo_prompt}" if geo_prompt else style_prefix
        tex_prompt = f"{style_prefix}, {tex_prompt}" if tex_prompt else style_prefix

    geo_prompt = geo_prompt[:char_budget]
    tex_prompt = tex_prompt[:char_budget]

    # Derive Meshy params
    all_p: Dict[str, list] = {}
    for did in pedal_chain_order:
        for p, v in domain_states.get(did, {}).items():
            all_p.setdefault(p.lower(), []).append(v)

    def ms(kws):
        vals = [v for p, vs in all_p.items() for k in kws if k in p for v in vs]
        return sum(vals) / len(vals) if vals else 0.5

    sharpness = ms(["sharp", "detail", "structural", "geometric", "complex"])
    complexity = ms(["complex", "detail", "structural", "branching", "depth"])
    optical = ms(["optical", "specular", "luminous", "glossy", "reflecti", "iridescen"])
    sym = ms(["symmetr", "radial", "bilateral", "mirror"])

    topology = "quad" if sharpness > 0.65 else "triangle"
    polycount = max(5000, min(200000, int(5000 * math.exp(complexity * 3.0))))
    has_surf = any(DOMAIN_CHANNEL_AFFINITY.get(d, (0.5, 0.5))[1] > 0.7 for d in pedal_chain_order)
    enable_pbr = has_surf or optical > 0.6
    symmetry_mode = "on" if sym > 0.7 else ("off" if sym < 0.3 else "auto")

    return {
        "geometry_prompt": geo_prompt,
        "texture_prompt": tex_prompt,
        "geometry_chars": len(geo_prompt),
        "texture_chars": len(tex_prompt),
        "geometry_tokens_used": geo_used,
        "texture_tokens_used": tex_used,
        "geometry_tokens_dropped": geo_dropped,
        "texture_tokens_dropped": tex_dropped,
        "channel_weights": channel_weights,
        "meshy_params": {
            "topology": topology,
            "target_polycount": polycount,
            "enable_pbr": enable_pbr,
            "symmetry_mode": symmetry_mode,
        },
    }


# ---------------------------------------------------------------------------
# Meshy API Client
# ---------------------------------------------------------------------------

MESHY_API_BASE = "https://api.meshy.ai/openapi/v2"
DEFAULT_POLL_INTERVAL = 5  # seconds
MAX_POLL_ATTEMPTS = 120    # 10 minutes at 5s intervals


async def _meshy_request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    api_key: str,
    json_body: Optional[dict] = None,
    params: Optional[dict] = None,
) -> dict:
    """Make authenticated request to Meshy API."""
    url = f"{MESHY_API_BASE}{path}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = await client.request(
        method, url, headers=headers, json=json_body, params=params, timeout=30.0
    )
    response.raise_for_status()
    if response.status_code == 200 and response.content:
        return response.json()
    return {"status": "ok"}


async def _poll_task(
    client: httpx.AsyncClient,
    task_id: str,
    api_key: str,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    max_attempts: int = MAX_POLL_ATTEMPTS,
) -> dict:
    """Poll a Meshy task until terminal state."""
    for attempt in range(max_attempts):
        task = await _meshy_request(client, "GET", f"/text-to-3d/{task_id}", api_key)
        status = task.get("status", "UNKNOWN")
        if status in ("SUCCEEDED", "FAILED", "CANCELED"):
            return task
        await asyncio.sleep(poll_interval)
    return {"status": "TIMEOUT", "id": task_id,
            "task_error": {"message": f"Polling timed out after {max_attempts * poll_interval}s"}}


# ---------------------------------------------------------------------------
# Pydantic Input Models
# ---------------------------------------------------------------------------

class DistillPromptInput(BaseModel):
    """Input for prompt distillation from multi-domain morphospace state."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    domain_states: Dict[str, Dict[str, float]] = Field(
        ...,
        description="Parameter coordinates per domain. "
                    "Example: {\"catastrophe\": {\"geometric_sharpness\": 0.8, ...}, "
                    "\"surface_design\": {\"specularity\": 0.9, ...}}"
    )
    domain_vocabularies: Dict[str, Dict[str, List[str]]] = Field(
        ...,
        description="Visual vocabulary per domain, keyed by category. "
                    "Example: {\"catastrophe\": {\"structure\": [\"cusp points\", ...]}}"
    )
    pedal_chain_order: Optional[List[str]] = Field(
        default=None,
        description="Domain ordering in the pedal chain. First = highest weight. "
                    "If omitted, uses alphabetical order."
    )
    subject_hint: str = Field(
        default="",
        description="Optional subject description prepended to geometry prompt. "
                    "Example: 'a dragon', 'an ornate mask'"
    )
    style_prefix: str = Field(
        default="",
        description="Optional style modifier prepended to both prompts. "
                    "Example: 'photorealistic', 'stylized low-poly'"
    )
    char_budget: int = Field(
        default=600,
        ge=100, le=600,
        description="Max characters per prompt. Meshy limit is 600."
    )


class Generate3DInput(BaseModel):
    """Input for full 3D generation pipeline (distill + preview + refine)."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    domain_states: Dict[str, Dict[str, float]] = Field(
        ..., description="Parameter coordinates per domain."
    )
    domain_vocabularies: Dict[str, Dict[str, List[str]]] = Field(
        ..., description="Visual vocabulary per domain."
    )
    pedal_chain_order: Optional[List[str]] = Field(
        default=None, description="Domain ordering in pedal chain."
    )
    subject_hint: str = Field(
        default="", description="Subject description for geometry prompt."
    )
    style_prefix: str = Field(
        default="", description="Style modifier for both prompts."
    )
    ai_model: str = Field(
        default="latest",
        description="Meshy model: 'meshy-5', 'meshy-6', or 'latest'"
    )
    pose_mode: str = Field(
        default="",
        description="Character pose: 'a-pose', 't-pose', or '' (none)"
    )
    skip_refine: bool = Field(
        default=False,
        description="If true, return after preview (geometry only, no texture)."
    )
    texture_image_url: Optional[str] = Field(
        default=None,
        description="Optional image URL to guide texturing instead of text prompt. "
                    "Useful for img2img workflows with morphospace-generated images."
    )


class CreatePreviewInput(BaseModel):
    """Input for creating a preview task directly."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    prompt: str = Field(
        ..., max_length=600,
        description="Geometry prompt, ≤600 chars."
    )
    ai_model: str = Field(default="latest", description="Meshy model ID.")
    topology: str = Field(default="triangle", description="'quad' or 'triangle'")
    target_polycount: int = Field(default=30000, ge=100, le=300000)
    symmetry_mode: str = Field(default="auto", description="'off', 'auto', or 'on'")
    pose_mode: str = Field(default="", description="'a-pose', 't-pose', or ''")
    should_remesh: Optional[bool] = Field(
        default=None,
        description="Enable remesh phase. Set true if customizing topology/polycount."
    )


class CreateRefineInput(BaseModel):
    """Input for creating a refine task from a completed preview."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    preview_task_id: str = Field(
        ..., min_length=1,
        description="Task ID of a SUCCEEDED preview task."
    )
    texture_prompt: str = Field(
        default="", max_length=600,
        description="Texture prompt, ≤600 chars."
    )
    texture_image_url: Optional[str] = Field(
        default=None,
        description="Image URL for texture guidance (overrides texture_prompt if provided)."
    )
    enable_pbr: bool = Field(
        default=True,
        description="Generate metallic, roughness, normal maps."
    )
    ai_model: str = Field(default="latest", description="Meshy model ID for refining.")


class CheckTaskInput(BaseModel):
    """Input for checking a task's status."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    task_id: str = Field(..., min_length=1, description="Meshy task ID to check.")


class ListTasksInput(BaseModel):
    """Input for listing recent tasks."""
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    page_num: int = Field(default=1, ge=1, description="Page number.")
    page_size: int = Field(default=10, ge=1, le=50, description="Results per page.")
    sort_by: str = Field(
        default="-created_at",
        description="Sort order: '+created_at' or '-created_at'"
    )


# ---------------------------------------------------------------------------
# Server Setup
# ---------------------------------------------------------------------------

# Module-level HTTP client — reused across all tool calls.
# For a long-running MCP server this avoids per-call connection overhead.
_http_client: Optional[httpx.AsyncClient] = None


def _get_client_and_key():
    """Get shared HTTP client and API key."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient()
    api_key = os.environ.get("MESHY_API_KEY", "")
    return _http_client, api_key


mcp = FastMCP("meshy_3d_mcp")


# ---------------------------------------------------------------------------
# Error Handling
# ---------------------------------------------------------------------------

def _handle_api_error(e: Exception) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        status = e.response.status_code
        try:
            body = e.response.json()
            msg = body.get("message", str(body))
        except Exception:
            msg = e.response.text[:200]
        if status == 401:
            return f"Error 401: Invalid API key. Check MESHY_API_KEY. Detail: {msg}"
        if status == 402:
            return f"Error 402: Insufficient credits. Detail: {msg}"
        if status == 404:
            return f"Error 404: Task not found. Detail: {msg}"
        if status == 429:
            return f"Error 429: Rate limited. Wait and retry. Detail: {msg}"
        return f"Error {status}: {msg}"
    if isinstance(e, httpx.TimeoutException):
        return "Error: Request timed out after 30s. Meshy may be under load — retry shortly."
    return f"Error: {type(e).__name__}: {str(e)[:200]}"


# ---------------------------------------------------------------------------
# Layer 1: Taxonomy / Info Tools
# ---------------------------------------------------------------------------

@mcp.tool(
    name="meshy_get_server_info",
    annotations={
        "readOnlyHint": True, "destructiveHint": False,
        "idempotentHint": True, "openWorldHint": False,
    }
)
async def meshy_get_server_info() -> str:
    """Get Meshy 3D MCP server metadata, capabilities, and integration status.

    Returns server version, available tools, domain channel mappings,
    and Meshy API configuration status.
    """
    has_key = bool(os.environ.get("MESHY_API_KEY", ""))
    return json.dumps({
        "server": "meshy_3d_mcp",
        "version": "1.0.0",
        "description": "Bridges Orbit Composer morphospace to Meshy Text-to-3D API",
        "meshy_api_configured": has_key,
        "char_budget": 600,
        "tools": [
            "meshy_get_server_info", "meshy_list_domain_affinities",
            "meshy_distill_prompts", "meshy_generate_3d",
            "meshy_create_preview", "meshy_create_refine",
            "meshy_check_task", "meshy_list_tasks",
        ],
        "architecture": {
            "distillation": "Multi-domain vocabulary → geometry/texture prompt pair",
            "channel_routing": "Structural domains → geometry, Surface domains → texture",
            "pedal_chain": "Serial modulation — domain order affects weight distribution",
            "meshy_workflow": "preview (geometry) → refine (texture + PBR maps)",
        },
        "supported_domains": len(DOMAIN_CHANNEL_AFFINITY),
        "output_formats": ["glb", "fbx", "usdz", "obj"],
    }, indent=2)


@mcp.tool(
    name="meshy_list_domain_affinities",
    annotations={
        "readOnlyHint": True, "destructiveHint": False,
        "idempotentHint": True, "openWorldHint": False,
    }
)
async def meshy_list_domain_affinities() -> str:
    """List all known domains and their geometry/texture channel affinities.

    Shows how each domain's vocabulary is routed between the geometry prompt
    (Meshy preview stage) and texture prompt (Meshy refine stage).

    Returns:
        JSON mapping domain_id → {geometry_affinity, texture_affinity}
    """
    result = {}
    for domain_id, (geo, tex) in sorted(DOMAIN_CHANNEL_AFFINITY.items()):
        channel = "geometry" if geo > tex else ("texture" if tex > geo else "balanced")
        result[domain_id] = {
            "geometry_affinity": geo,
            "texture_affinity": tex,
            "primary_channel": channel,
        }
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Layer 2: Deterministic Distillation Tools
# ---------------------------------------------------------------------------

@mcp.tool(
    name="meshy_distill_prompts",
    annotations={
        "readOnlyHint": True, "destructiveHint": False,
        "idempotentHint": True, "openWorldHint": False,
    }
)
async def meshy_distill_prompts(params: DistillPromptInput) -> str:
    """Compress multi-domain morphospace vocabulary into Meshy-compatible prompt pair.

    Takes domain parameter states and visual vocabularies (from domain MCP servers),
    routes vocabulary through geometry/texture channels based on domain affinity
    and pedal chain ordering, and produces two prompts under 600 chars each.

    Also derives recommended Meshy API parameters (topology, polycount, PBR, symmetry)
    from the aggregate morphospace state.

    Cost: 0 tokens, 0 API calls (pure deterministic computation).

    Args:
        params (DistillPromptInput): Domain states, vocabularies, chain order, hints.

    Returns:
        str: JSON with geometry_prompt, texture_prompt, meshy_params, channel_weights.
    """
    result = distill_prompts_core(
        domain_states=params.domain_states,
        domain_vocabularies=params.domain_vocabularies,
        pedal_chain_order=params.pedal_chain_order,
        char_budget=params.char_budget,
        style_prefix=params.style_prefix,
        subject_hint=params.subject_hint,
    )
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Layer 3: Meshy API Lifecycle Tools
# ---------------------------------------------------------------------------

@mcp.tool(
    name="meshy_generate_3d",
    annotations={
        "readOnlyHint": False, "destructiveHint": False,
        "idempotentHint": False, "openWorldHint": True,
    }
)
async def meshy_generate_3d(params: Generate3DInput) -> str:
    """Full 3D generation pipeline: distill prompts → preview → poll → refine → poll.

    This is the primary integration tool. It takes morphospace state and vocabulary
    from domain MCP servers, distills them into Meshy prompts, creates a preview
    task (geometry), waits for completion, then creates a refine task (texture),
    and returns the final model URLs.

    Typical execution time: 2-5 minutes depending on complexity.

    Cost: 20 credits (preview) + 10 credits (refine) = 30 credits for Meshy-6.

    Args:
        params (Generate3DInput): Full pipeline parameters including domain states,
            vocabularies, model selection, and optional texture image URL.

    Returns:
        str: JSON with distillation results, preview task, refine task, and model_urls.
    """
    client, api_key = _get_client_and_key()

    if not api_key:
        return json.dumps({"error": "MESHY_API_KEY not configured. Set environment variable."})

    # Step 1: Distill prompts
    distilled = distill_prompts_core(
        domain_states=params.domain_states,
        domain_vocabularies=params.domain_vocabularies,
        pedal_chain_order=params.pedal_chain_order,
        subject_hint=params.subject_hint,
        style_prefix=params.style_prefix,
    )

    mp = distilled["meshy_params"]
    result = {"distillation": distilled, "pipeline_stage": "preview_submitted"}

    # Step 2: Create preview
    try:
        preview_body = {
            "mode": "preview",
            "prompt": distilled["geometry_prompt"],
            "ai_model": params.ai_model,
            "topology": mp["topology"],
            "target_polycount": mp["target_polycount"],
            "symmetry_mode": mp["symmetry_mode"],
        }
        if params.pose_mode:
            preview_body["pose_mode"] = params.pose_mode
        if mp["topology"] == "quad" or mp["target_polycount"] != 30000:
            preview_body["should_remesh"] = True

        resp = await _meshy_request(client, "POST", "/text-to-3d", api_key, preview_body)
        preview_id = resp.get("result", "")
        result["preview_task_id"] = preview_id
    except Exception as e:
        result["error"] = _handle_api_error(e)
        return json.dumps(result, indent=2)

    # Step 3: Poll preview
    result["pipeline_stage"] = "preview_polling"
    try:
        preview_task = await _poll_task(client, preview_id, api_key)
        result["preview_task"] = preview_task
        result["pipeline_stage"] = f"preview_{preview_task.get('status', 'UNKNOWN').lower()}"

        if preview_task.get("status") != "SUCCEEDED":
            result["error"] = f"Preview failed: {preview_task.get('task_error', {}).get('message', 'unknown')}"
            return json.dumps(result, indent=2)
    except Exception as e:
        result["error"] = _handle_api_error(e)
        return json.dumps(result, indent=2)

    if params.skip_refine:
        result["pipeline_stage"] = "complete_preview_only"
        return json.dumps(result, indent=2)

    # Step 4: Create refine
    result["pipeline_stage"] = "refine_submitted"
    try:
        refine_body = {
            "mode": "refine",
            "preview_task_id": preview_id,
            "enable_pbr": mp["enable_pbr"],
            "ai_model": params.ai_model,
        }
        if params.texture_image_url:
            refine_body["texture_image_url"] = params.texture_image_url
        else:
            refine_body["texture_prompt"] = distilled["texture_prompt"]

        resp = await _meshy_request(client, "POST", "/text-to-3d", api_key, refine_body)
        refine_id = resp.get("result", "")
        result["refine_task_id"] = refine_id
    except Exception as e:
        result["error"] = _handle_api_error(e)
        return json.dumps(result, indent=2)

    # Step 5: Poll refine
    result["pipeline_stage"] = "refine_polling"
    try:
        refine_task = await _poll_task(client, refine_id, api_key)
        result["refine_task"] = refine_task
        result["pipeline_stage"] = f"refine_{refine_task.get('status', 'UNKNOWN').lower()}"

        if refine_task.get("status") == "SUCCEEDED":
            result["pipeline_stage"] = "complete"
            result["model_urls"] = refine_task.get("model_urls", {})
            result["thumbnail_url"] = refine_task.get("thumbnail_url", "")
            result["texture_urls"] = refine_task.get("texture_urls", [])
    except Exception as e:
        result["error"] = _handle_api_error(e)

    return json.dumps(result, indent=2)


@mcp.tool(
    name="meshy_create_preview",
    annotations={
        "readOnlyHint": False, "destructiveHint": False,
        "idempotentHint": False, "openWorldHint": True,
    }
)
async def meshy_create_preview(params: CreatePreviewInput) -> str:
    """Create a Meshy Text-to-3D preview task (geometry only, no texture).

    Use this for fine-grained control when you want to manage the lifecycle
    yourself. Returns the task ID immediately — use meshy_check_task to poll.

    Cost: 20 credits (Meshy-6) or 5 credits (older models).

    Args:
        params (CreatePreviewInput): Prompt, model, topology, polycount, symmetry, pose.

    Returns:
        str: JSON with task_id.
    """
    client, api_key = _get_client_and_key()
    if not api_key:
        return json.dumps({"error": "MESHY_API_KEY not configured."})

    body = {
        "mode": "preview",
        "prompt": params.prompt,
        "ai_model": params.ai_model,
        "topology": params.topology,
        "target_polycount": params.target_polycount,
        "symmetry_mode": params.symmetry_mode,
    }
    if params.pose_mode:
        body["pose_mode"] = params.pose_mode
    if params.should_remesh is not None:
        body["should_remesh"] = params.should_remesh
    elif params.topology == "quad" or params.target_polycount != 30000:
        body["should_remesh"] = True

    try:
        resp = await _meshy_request(client, "POST", "/text-to-3d", api_key, body)
        return json.dumps({"task_id": resp.get("result", ""), "mode": "preview",
                           "prompt_chars": len(params.prompt)}, indent=2)
    except Exception as e:
        return json.dumps({"error": _handle_api_error(e)})


@mcp.tool(
    name="meshy_create_refine",
    annotations={
        "readOnlyHint": False, "destructiveHint": False,
        "idempotentHint": False, "openWorldHint": True,
    }
)
async def meshy_create_refine(params: CreateRefineInput) -> str:
    """Create a Meshy Text-to-3D refine task from a completed preview.

    Adds texture to an existing preview mesh. The preview must have
    status SUCCEEDED. Returns task ID — use meshy_check_task to poll.

    Cost: 10 credits per texturing task.

    Args:
        params (CreateRefineInput): Preview task ID, texture prompt or image URL, PBR setting.

    Returns:
        str: JSON with task_id.
    """
    client, api_key = _get_client_and_key()
    if not api_key:
        return json.dumps({"error": "MESHY_API_KEY not configured."})

    body = {
        "mode": "refine",
        "preview_task_id": params.preview_task_id,
        "enable_pbr": params.enable_pbr,
        "ai_model": params.ai_model,
    }
    if params.texture_image_url:
        body["texture_image_url"] = params.texture_image_url
    elif params.texture_prompt:
        body["texture_prompt"] = params.texture_prompt

    try:
        resp = await _meshy_request(client, "POST", "/text-to-3d", api_key, body)
        return json.dumps({"task_id": resp.get("result", ""), "mode": "refine",
                           "preview_task_id": params.preview_task_id}, indent=2)
    except Exception as e:
        return json.dumps({"error": _handle_api_error(e)})


@mcp.tool(
    name="meshy_check_task",
    annotations={
        "readOnlyHint": True, "destructiveHint": False,
        "idempotentHint": True, "openWorldHint": True,
    }
)
async def meshy_check_task(params: CheckTaskInput) -> str:
    """Check the status of a Meshy Text-to-3D task (preview or refine).

    Returns the full task object including progress, status, model URLs
    (if complete), and any error information.

    Args:
        params (CheckTaskInput): Task ID to check.

    Returns:
        str: JSON task object with status, progress, model_urls, etc.
    """
    client, api_key = _get_client_and_key()
    if not api_key:
        return json.dumps({"error": "MESHY_API_KEY not configured."})

    try:
        task = await _meshy_request(client, "GET", f"/text-to-3d/{params.task_id}", api_key)
        return json.dumps(task, indent=2)
    except Exception as e:
        return json.dumps({"error": _handle_api_error(e)})


@mcp.tool(
    name="meshy_list_tasks",
    annotations={
        "readOnlyHint": True, "destructiveHint": False,
        "idempotentHint": True, "openWorldHint": True,
    }
)
async def meshy_list_tasks(params: ListTasksInput) -> str:
    """List recent Meshy Text-to-3D tasks with pagination.

    Returns task summaries including status, prompts, and model URLs.

    Args:
        params (ListTasksInput): Pagination and sort parameters.

    Returns:
        str: JSON array of task objects.
    """
    client, api_key = _get_client_and_key()
    if not api_key:
        return json.dumps({"error": "MESHY_API_KEY not configured."})

    try:
        query_params = {
            "page_num": params.page_num,
            "page_size": params.page_size,
            "sort_by": params.sort_by,
        }
        # Note: Meshy list endpoint is /v2/text-to-3d (not /openapi/v2)
        url = "https://api.meshy.ai/v2/text-to-3d"
        headers = {"Authorization": f"Bearer {api_key}"}
        resp = await client.get(url, headers=headers, params=query_params, timeout=15.0)
        resp.raise_for_status()
        tasks = resp.json()

        # Compact summary for each task
        summaries = []
        for t in (tasks if isinstance(tasks, list) else [tasks]):
            summaries.append({
                "id": t.get("id"),
                "type": t.get("type"),
                "status": t.get("status"),
                "progress": t.get("progress"),
                "prompt": t.get("prompt", "")[:80],
                "created_at": t.get("created_at"),
                "has_models": bool(t.get("model_urls")),
            })
        return json.dumps({"tasks": summaries, "count": len(summaries),
                           "page": params.page_num}, indent=2)
    except Exception as e:
        return json.dumps({"error": _handle_api_error(e)})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    if "--transport" in sys.argv and "http" in sys.argv:
        port_idx = sys.argv.index("--port") + 1 if "--port" in sys.argv else None
        port = int(sys.argv[port_idx]) if port_idx else 8400
        host = "127.0.0.1"
        if "--host" in sys.argv:
            host_idx = sys.argv.index("--host") + 1
            host = sys.argv[host_idx]
        mcp.run(transport="streamable-http", host=host, port=port)
    else:
        mcp.run()
