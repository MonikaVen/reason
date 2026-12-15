import { DATASET_CATALOG, HUGGINGFACE_MODELS, PRESETS, TECHNIQUE_CATALOG } from "@/lib/engine/catalog"
import { huggingfaceConfigured, localVllmStatus } from "@/lib/server/runs"

export async function GET() {
  const vllm = await localVllmStatus()
  return Response.json({
    datasets: DATASET_CATALOG,
    techniques: TECHNIQUE_CATALOG,
    presets: PRESETS,
    huggingfaceModels: HUGGINGFACE_MODELS,
    models: { huggingface: huggingfaceConfigured(), vllm: vllm.up, servedModel: vllm.model },
  })
}
