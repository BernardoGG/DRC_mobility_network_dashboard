# DRC health-zone mobility network dashboard

Standalone interactive map for exploring **shortest paths between DRC MoH health zones** on mobility and road networks. The build embeds zone polygons and edge lists into a single HTML file (Leaflet + client-side Dijkstra / A\*), so the published site needs no backend.

## What it shows

| Layer | Source (in [BDBV2026-Data](https://github.com/INRB-UMIE/BDBV2026-Data)) | Graph | Edge meaning |
|-------|------------------------------------------------------------------------|-------|--------------|
| Flowminder inflow / outflow | `data/flowminder/processed/flowminder__*_202604__static.matrix.csv` | Sparse (non-zero flows) | Higher flow → **lower** friction |
| OSRM road distance / travel time | `data/osrm/processed/osrm__*__static.matrix.csv` | 6-nearest neighbours | Higher distance/time → **higher** friction |

Zone geometry and labels come from `build/drc_health_zones.geojson` (canonical `nom` / province). Flowminder matrices are currently pinned to the April 2026 (`202604`) release in `build_network_dashboard.py`; update those paths when a newer matrix should become the default.

## Repository layout

```
DRC_mobility_network_dashboard/
├── build_network_dashboard.py          # builds the self-contained HTML
├── requirements.txt
├── network_healthzone_shortest_path_dashboard.html   # named build artefact
├── index.html                          # same content; GitHub Pages entry point
├── .github/workflows/
│   └── build-and-publish-pages.yml     # ingest data + rebuild + commit HTML
└── README.md
```

Raw GeoJSON and matrices are **not** stored here. They are read at build time from [BDBV2026-Data](https://github.com/INRB-UMIE/BDBV2026-Data).

## Local build

**Prerequisite:** a built checkout of `BDBV2026-Data` that contains at least:

- `build/drc_health_zones.geojson`
- the Flowminder and OSRM matrix CSVs listed above

Place it as a **sibling** folder or a nested `./BDBV2026-Data`, or set `BDBV_DATA_ROOT`:

```text
Ebola_BDBV_DRC_2026/
├── BDBV2026-Data/
│   ├── build/drc_health_zones.geojson
│   └── data/{flowminder,osrm}/processed/…
└── DRC_mobility_network_dashboard/
```

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# optional if the data repo is not sibling/nested:
# export BDBV_DATA_ROOT=/path/to/BDBV2026-Data

python build_network_dashboard.py
```

Open `index.html` (or `network_healthzone_shortest_path_dashboard.html`) in a browser.

## Hosting on GitHub Pages

The published site is the committed **`index.html`** at the repository root (same pattern as `BDBV2026-Epidemic_Dashboard`).

### One-time repo settings

1. Push this repository to GitHub (public, or private with Pages enabled for the org).
2. **Settings → Pages**
   - **Source:** Deploy from a branch  
   - **Branch:** `main`  
   - **Folder:** `/ (root)`
3. Wait for the Pages site to appear at  
   `https://<org-or-user>.github.io/<repo-name>/`  
   (exact URL depends on org Pages configuration).

No custom domain or `gh-pages` branch is required unless you prefer that layout later.

### What CI commits

The workflow rebuilds both:

- `index.html` — what Pages serves  
- `network_healthzone_shortest_path_dashboard.html` — stable named artefact  

and pushes them to `main`. Pages then republishes from that commit.

---

## GitHub Actions: auto-ingest GeoJSON and rebuild

### Workflow in this repo

File: [`.github/workflows/build-and-publish-pages.yml`](.github/workflows/build-and-publish-pages.yml)

| Trigger | When |
|---------|------|
| `push` to `main` | Script / workflow / deps change (HTML artefacts ignored to avoid loops) |
| `workflow_dispatch` | Manual rebuild; optional `data_repo_ref` |
| `repository_dispatch` type `data-updated` | Fired by `BDBV2026-Data` after a release or manual trigger |

**Job steps (summary):**

1. Resolve which `BDBV2026-Data` ref to use (dispatch payload → manual input → latest GitHub **release** → fallback `main`).
2. Check out this repo and `INRB-UMIE/BDBV2026-Data` **with Git LFS** into `dashboard/BDBV2026-Data` (needed for large GeoJSON / matrices).
3. Install Python deps from `requirements.txt`.
4. Run `python build_network_dashboard.py` with `BDBV_DATA_ROOT` pointing at that checkout (reads latest `build/drc_health_zones.geojson` plus matrices).
5. Commit and push updated `index.html` and `network_healthzone_shortest_path_dashboard.html` if they changed.

**Permissions / secrets**

| Item | Purpose |
|------|---------|
| `permissions: contents: write` | Allow the job to push rebuilt HTML |
| `GITHUB_TOKEN` | Checkout this repo + push (default) |
| `DATA_REPO_TOKEN` (optional) | Contents: Read on `BDBV2026-Data` **only if that repo is private** |

### Workflow / dispatch on the data repo

`BDBV2026-Data` already dispatches `data-updated` to the epidemic dashboard (`trigger-dashboard-rebuild.yml` and `release.yml`). To keep this mobility site in sync with new GeoJSON builds, **also** dispatch to this repository.

Add a second target (or parameterise the existing one), for example:

```yaml
# In BDBV2026-Data — after a successful release / on workflow_dispatch
- name: Trigger mobility dashboard rebuild
  env:
    GH_TOKEN: ${{ secrets.MOBILITY_DASHBOARD_DISPATCH_TOKEN }}
    MOBILITY_REPO: INRB-UMIE/DRC_mobility_network_dashboard   # adjust to real name
  run: |
    set -euo pipefail
    jq -n \
      --arg data_ref "${{ github.sha }}" \
      --arg sha "${{ github.sha }}" \
      --arg dashboard_branch "main" \
      '{event_type: "data-updated", client_payload: {data_ref: $data_ref, sha: $sha, dashboard_branch: $dashboard_branch}}' \
      | gh api --method POST "repos/${MOBILITY_REPO}/dispatches" --input -
```

**Secret on `BDBV2026-Data`:** a fine-grained PAT (`MOBILITY_DASHBOARD_DISPATCH_TOKEN`) with **Contents: Read** and ability to create **repository dispatches** (or classic PAT with `repo` scope) on this mobility dashboard repo.

**Payload contract** (same as the epidemic dashboard):

```json
{
  "event_type": "data-updated",
  "client_payload": {
    "data_ref": "<branch|tag|sha of BDBV2026-Data>",
    "sha": "<optional commit SHA>",
    "dashboard_branch": "main"
  }
}
```

### End-to-end flow

```mermaid
sequenceDiagram
  participant Data as BDBV2026-Data
  participant GHA as Mobility CI
  participant Pages as GitHub Pages

  Data->>Data: QA + build GeoJSON / matrices
  Data->>Data: Release or trigger-dashboard-rebuild
  Data->>GHA: repository_dispatch data-updated
  GHA->>Data: checkout ref + LFS
  GHA->>GHA: build_network_dashboard.py
  GHA->>GHA: commit index.html
  GHA->>Pages: Pages rebuilds from main /
  Pages-->>Pages: public HTML site
```

### Manual rebuild

Actions → **Build and publish pages** → Run workflow → optionally set `data_repo_ref` (e.g. `main`, a release tag, or a SHA).

---

## Notes

- The HTML is self-contained (~1–2 MB). No CDN backend is required beyond Leaflet assets loaded from the public CDN in the template.
- Updating zone names or geometry only requires a new `BDBV2026-Data` build + a CI run; no hand-editing of the HTML.
- Changing which Flowminder month is default still requires editing `MATRIX_SPECS` in `build_network_dashboard.py` (or a follow-up change to auto-pick the latest `flowminder__*_YYYYMM__*.matrix.csv`).
