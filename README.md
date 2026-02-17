# meshy-3d-mcp

MCP server that bridges [Orbit Composer](https://github.com/dmarsters/orbit-composer) morphospace navigation to [Meshy's Text-to-3D API](https://docs.meshy.ai/en/api/text-to-3d).

Takes multi-domain aesthetic vocabularies from your existing domain MCP servers (Catastrophe Morph, Surface Design, Diatom Morph, etc.), compresses them through a prompt distillation layer into Meshy's 600-character budget, and drives the full preview→refine lifecycle to produce textured 3D models.

## Architecture

```
Orbit Composer frontend
  → domain MCP servers (catastrophe, surface, diatom, …)
  → meshy-3d-mcp
      ├── prompt distillation (multi-domain vocab → geometry/texture prompts)
      ├── parameter derivation (morphospace state → topology, polycount, PBR, symmetry)
      └── Meshy API client (preview → poll → refine → poll → model URLs)
```

### Channel Routing

The distillation layer classifies each domain's vocabulary contribution as primarily **structural** (→ geometry prompt) or **surface** (→ texture prompt):

| Domain | Geometry | Texture | Primary Channel |
|---|---|---|---|
| catastrophe | 0.85 | 0.15 | geometry |
| diatom | 0.80 | 0.20 | geometry |
| slime_mold | 0.90 | 0.10 | geometry |
| surface_design | 0.10 | 0.90 | texture |
| eye_makeup | 0.15 | 0.85 | texture |
| reflective_surfaces | 0.05 | 0.95 | texture |
| microscopy | 0.45 | 0.55 | balanced |
| nuclear | 0.50 | 0.50 | balanced |

Pedal chain order matters — the first domain in the chain gets weight 1.0, the last gets 0.4. Parameter values further modulate weights: high `geometric_sharpness` boosts geometry contribution, high `optical_intensity` boosts texture.

## Installation

```bash
pip install meshy-3d-mcp
```

Or from source:

```bash
git clone https://github.com/dmarsters/meshy-3d-mcp.git
cd meshy-3d-mcp
pip install -e .
```

### Requirements

- Python ≥ 3.10
- `fastmcp` ≥ 2.3, < 3 (standalone FastMCP with streamable HTTP support)
- `httpx` (async HTTP client)
- `pydantic` ≥ 2.0

## Configuration

Set your Meshy API key as an environment variable:

```bash
export MESHY_API_KEY="your-key-here"
```

Get a key at [meshy.ai](https://www.meshy.ai/).

## Deployment

There are three ways to run the server depending on how you're connecting to it.

### Option A: Orbit Composer integration (recommended)

The Orbit Composer frontend calls MCP servers as URLs passed in Anthropic API `mcp_servers` parameter from the browser. The Meshy server runs as a local HTTP service, and Vite proxies requests to it so the Meshy API key stays server-side.

**1. Start the MCP server:**

```bash
export MESHY_API_KEY="your-key-here"
meshy-3d-mcp --transport http --port 8400
```

Or using the `fastmcp` CLI (avoids running your `__main__` block):

```bash
fastmcp run meshy_3d_mcp_server.py --transport streamable-http --port 8400
```

Either way, this starts a streamable HTTP MCP endpoint at `http://localhost:8400/mcp`.

**2. Add a Vite proxy route** in your `orbit-composer/vite.config.js`:

```js
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')

  return {
    plugins: [react(), tailwindcss()],
    server: {
      proxy: {
        // Existing Replicate proxy
        '/replicate-api': {
          target: 'https://api.replicate.com',
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/replicate-api/, ''),
          configure: (proxy) => {
            proxy.on('proxyReq', (proxyReq) => {
              const token = env.VITE_REPLICATE_API_TOKEN
              if (token) {
                proxyReq.setHeader('Authorization', `Bearer ${token}`)
              }
            })
          },
        },
        // Meshy 3D MCP server proxy
        '/meshy-mcp': {
          target: 'http://localhost:8400',
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/meshy-mcp/, ''),
        },
      },
    },
  }
})
```

**3. Reference the server** in your Anthropic API calls alongside existing domain servers:

```js
const response = await fetch("https://api.anthropic.com/v1/messages", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: "claude-sonnet-4-20250514",
    max_tokens: 1000,
    messages: [{ role: "user", content: userPrompt }],
    mcp_servers: [
      // Existing domain servers
      { type: "url", url: "https://catastrophe-morph-mcp.fastmcp.app/mcp", name: "catastrophe-morph" },
      { type: "url", url: "https://diatom-morph-mcp.fastmcp.app/mcp", name: "diatom-morph" },
      // Meshy 3D via Vite proxy (keeps API key server-side)
      { type: "url", url: "/meshy-mcp/mcp", name: "meshy-3d" },
    ],
  })
});
```

**4. Add your Meshy key** to `.env` in the orbit-composer root (alongside your existing keys):

```bash
echo 'MESHY_API_KEY=your-key-here' >> ~/Documents/orbit-composer/.env
```

Then restart both processes — Vite picks up `.env` changes only on restart.

### Option B: FastMCP cloud deployment

If you'd rather not run a local process, deploy to FastMCP alongside your existing domain servers:

```bash
fastmcp deploy meshy_3d_mcp_server.py --name meshy-3d-mcp
```

Set `MESHY_API_KEY` as an environment secret in the FastMCP dashboard. The server will be available at `https://meshy-3d-mcp.fastmcp.app/mcp` and you can reference it directly in your `mcp_servers` array without the Vite proxy:

```js
mcp_servers: [
  { type: "url", url: "https://meshy-3d-mcp.fastmcp.app/mcp", name: "meshy-3d" },
]
```

### Option C: Claude Desktop / stdio

For local use with Claude Desktop (not Orbit Composer), add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "meshy-3d": {
      "command": "meshy-3d-mcp",
      "env": {
        "MESHY_API_KEY": "your-key-here"
      }
    }
  }
}
```

This uses stdio transport (the default when no `--transport` flag is passed).

### Verifying the connection

Once running, test with `meshy_get_server_info`:

```
> meshy_get_server_info()

{
  "server": "meshy_3d_mcp",
  "meshy_api_configured": true,
  "supported_domains": 17,
  ...
}
```

If `meshy_api_configured` is `false`, the `MESHY_API_KEY` environment variable isn't reaching the server.

## Tools

### Layer 1 — Taxonomy (0 cost)

**`meshy_get_server_info`** — Server metadata, capabilities, integration status.

**`meshy_list_domain_affinities`** — Shows geometry/texture channel routing for all 17 known domains.

### Layer 2 — Deterministic (0 cost, 0 API calls)

**`meshy_distill_prompts`** — The core compression engine. Takes domain parameter states and visual vocabularies, routes through geometry/texture channels, returns two ≤600-char prompts plus derived Meshy API parameters.

```python
# Input
{
  "domain_states": {
    "catastrophe": {"geometric_sharpness": 0.8, "optical_intensity": 0.65, ...},
    "surface_design": {"specularity": 0.85, ...}
  },
  "domain_vocabularies": {
    "catastrophe": {"structure": ["cusp points", "sharp vertices", ...]},
    "surface_design": {"finish": ["mirror-depth reflections", ...]}
  },
  "pedal_chain_order": ["catastrophe", "surface_design"],
  "subject_hint": "a dragon skull"
}

# Output
{
  "geometry_prompt": "a dragon skull, cusp points, sharp vertices, ...",
  "texture_prompt": "mirror-depth reflections, wet-look lacquer gloss, ...",
  "meshy_params": {
    "topology": "quad",
    "target_polycount": 49870,
    "enable_pbr": true,
    "symmetry_mode": "auto"
  }
}
```

### Layer 3 — Meshy API Lifecycle

**`meshy_generate_3d`** — Full pipeline in one call. Distills prompts, creates preview, polls to completion, creates refine, polls to completion, returns model URLs. Typical runtime: 2–5 minutes. Cost: ~30 Meshy credits.

**`meshy_create_preview`** — Start a preview task (geometry only). Returns task ID immediately.

**`meshy_create_refine`** — Start a refine task from a completed preview. Adds texture and PBR maps.

**`meshy_check_task`** — Poll any task's status, progress, and results.

**`meshy_list_tasks`** — List recent tasks with pagination.

## Meshy Parameter Derivation

The distillation layer automatically derives Meshy API parameters from your morphospace state:

| Morphospace Signal | Meshy Parameter | Mapping |
|---|---|---|
| High sharpness/detail | `topology: "quad"` | Clean edges for geometric forms |
| Complexity aggregate | `target_polycount` | 5k–200k exponential scaling |
| Surface domain present OR high optical | `enable_pbr: true` | Metallic/roughness/normal maps |
| High symmetry signals | `symmetry_mode: "on"` | Bilateral/radial enforcement |

## Standalone Distillation Module

`prompt_distillation.py` is the full standalone version of the distillation layer with additional utilities:

- `distillation_report()` — human-readable compression report with channel weight visualization
- `build_meshy_preview_payload()` / `build_meshy_refine_payload()` — Meshy-ready JSON builders
- `vocabulary_from_*()` adapters for each MCP domain server's response format
- Self-test with 3-domain composition example

Useful for development and debugging outside the MCP server context.

## Output Formats

Meshy returns models in multiple formats via `model_urls`:

- **GLB** — Web viewers, Three.js, Babylon.js
- **FBX** — Unity, Unreal Engine, Blender
- **USDZ** — Apple AR Quick Look, Reality Composer
- **OBJ + MTL** — Universal compatibility

When PBR is enabled, `texture_urls` includes metallic, roughness, and normal maps.

## Credit Costs (Meshy-6)

| Operation | Credits |
|---|---|
| Preview (geometry) | 20 |
| Refine with text prompt | 10 |
| Refine with image guidance | 10 |
| Full pipeline (`meshy_generate_3d`) | 30 |

## License

MIT
