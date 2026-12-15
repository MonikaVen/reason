import { requireIdentity } from "../../../../cursor/identity"
import { DATASET_CATALOG, HUGGINGFACE_MODELS, PRESETS, TECHNIQUE_CATALOG } from "@/lib/engine/catalog"
import { huggingFaceAccess, localVllmStatus } from "@/lib/server/runs"

export async function GET(request: Request) {
  const identity = await requireIdentity(request)
  if (identity instanceof Response) return identity
  const [access, vllm] = await Promise.all([huggingFaceAccess(identity.sub), localVllmStatus()])
  return Response.json(
    {
      datasets: DATASET_CATALOG,
      techniques: TECHNIQUE_CATALOG,
      presets: PRESETS,
      huggingfaceModels: HUGGINGFACE_MODELS,
      models: { huggingface: access.ready, tokenSource: access.source, vllm: vllm.up, servedModel: vllm.model },
    },
    { headers: { "cache-control": "private, no-store" } },
  )
}
