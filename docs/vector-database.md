# Vector database: building and shipping it

Internal notes for the team. Deployments get the vector database ready-made (see `DEPLOY.md`,
step 5); this is how we produce and maintain it.

## What it holds

Two Qdrant collections, both derived from files in this repo:

| Collection    | Built from                                    | Points | Built by                                |
| ------------- | --------------------------------------------- | ------ | --------------------------------------- |
| `museum_text` | the documents in `data/`                      | 1617   | `scripts/load_documents.py`, Qwen3-Embedding-0.6B |
| `clip`        | the exhibit images in `image_service/images/` | 5      | the image service's `/index`, CLIP      |

Building both from source takes about 6 minutes of CPU embedding on 32 cores, almost all of it
`museum_text`.

## How a deployment gets it

We ship it in git as Qdrant snapshots: `qdrant_snapshots/museum_text.snapshot` (~17 MB) and
`qdrant_snapshots/clip.snapshot` (~0.5 MB). A deployment gets them with the checkout, so
`DEPLOY.md` doesn't mention them. Snapshots are Qdrant's portable format: they restore into a
different Qdrant version, which a copy of `.stack/qdrant` does not.

On every start of `docker-compose.gpu.yml`, the `seed` service (`scripts/seed.py`) does this
for each collection:

1. If it has data, leave it alone.
2. Otherwise, if `qdrant_snapshots/<collection>.snapshot` exists, restore it.
3. Otherwise, build it from source.

An empty collection counts as missing, because the image service creates an empty `clip` when
it starts.

## Exporting snapshots

On a machine where the stack runs with a complete database:

```bash
docker compose -f docker-compose.gpu.yml run --rm --no-deps \
  -v ./qdrant_snapshots:/snapshots -v ./scripts:/app/scripts:ro \
  seed uv run --frozen --no-dev python scripts/qdrant_snapshot.py export /snapshots
```

This writes both files into `qdrant_snapshots/`. The script runs inside the backend image
because Qdrant's port is only reachable from inside the stack. Mounting `./scripts` uses the
script from your checkout, so it works without rebuilding the image.

`import /snapshots` in place of `export` restores manually, with the same rule as `seed`:
collections that already have data are skipped.

## After changing the content

Nothing checks whether the data is current: `seed` and the import both skip a collection that
has data. After changing `data/`, the exhibit images, the chunking or the embedding model:

1. Stop the stack and delete `.stack/qdrant` and `qdrant_snapshots/*.snapshot`. Without the
   second, `seed` restores the old data instead of rebuilding.
2. Start the stack. `seed` finds no snapshots and rebuilds both collections from source.
3. Check the result, export new snapshots as above, and commit them.

A deployment that already has a database keeps it after `git pull`, because `seed` only fills
empty collections. Tell them to stop the stack, delete `.stack/qdrant` and start again.

Each update adds the snapshots' ~18 MB to the git history, so batch content changes rather
than exporting after every edit.

Snapshots must match the embedding model the backend runs: vectors from a different model
load without error but make retrieval useless.

## Known gap

The exhibit images include Ameca (`ameca_roboter.jpg`), but none of the documents in `data/`
mention it, so the chat says Ameca is not part of the exhibition. Fixing that needs a source
document about Ameca, followed by a rebuild as above.
