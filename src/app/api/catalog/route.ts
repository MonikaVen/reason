import { DATASET_CATALOG, PRESETS, TECHNIQUE_CATALOG } from "@/lib/engine/catalog"
import { remoteAvailability } from "@/lib/server/runs"

export function GET() {
  return Response.json({
    datasets: DATASET_CATALOG,
    techniques: TECHNIQUE_CATALOG,
    presets: PRESETS,
    models: remoteAvailability(),
  })
}
