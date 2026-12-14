import { DATASET_CATALOG, PRESETS, TECHNIQUE_CATALOG } from "@/lib/engine/catalog"
import { localVllmStatus } from "@/lib/server/runs"

export async function GET() {
  const vllm = await localVllmStatus()
  return Response.json({
    datasets: DATASET_CATALOG,
    techniques: TECHNIQUE_CATALOG,
    presets: PRESETS,
    models: { demo: true, vllm: vllm.up, servedModel: vllm.model },
  })
}
